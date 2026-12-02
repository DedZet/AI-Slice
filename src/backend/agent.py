"""Bridge a Chat Completions tool request to the job-scoped MCP process."""
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

import httpx2
from mcp import Client, StdioServerParameters

from contracts import JOBS, WorkflowError, load_profile, process_summary
from orca import PROGRAM_FILES_KEYS

STEPS = ("inspect_model", "analyze_orientations", "set_parameters", "preview_model")


def local_arguments(step, results, variants, prompt, previous):
    text = prompt.lower()
    if step == "analyze_orientations":
        args = {"load_model_xyz": previous["load_model_xyz"], "priority": previous.get("layout_priority", "balanced")} if previous else {}
        direction = re.search(r"(?:вдоль|по оси)\s*(?:оси\s*)?([xyzхуз])\b", text)
        if direction:
            axis = "xyz".index(direction[1].translate(str.maketrans("хуз", "xyz")))
            args["load_model_xyz"] = [int(index == axis) for index in range(3)]
        if re.search(r"без поддерж|меньше поддерж|минимум поддерж|эконом\w* пластик", text):
            args["priority"] = "min-support"
        elif re.search(r"устойчив|держалась|над[её]жнее\s+на столе", text):
            args["priority"] = "stability"
        return args
    if step != "set_parameters":
        return {}
    priority = previous["variant"]["priority"] if previous else "balanced"
    target = previous["variant"]["infill_pct"] if previous else None
    for key, pattern in (
        ("strength", r"прочн|креп|strength"),
        ("quality", r"качеств|детал|гладк|уменьш\w* высот\w* слоя|quality"),
        ("speed", r"быстр|скорост|speed"),
        ("balanced", r"баланс|balanced"),
    ):
        if re.search(pattern, text):
            priority = key
            target = None
            break
    percentage = re.search(r"(\d{1,3})\s*%", text)
    if percentage:
        target = int(percentage[1])
    support = "none" if re.search(r"без поддерж|отключ\w* поддерж", text) else None
    if support is None and re.search(r"древовид|включ\w* поддерж", text):
        support = "tree"
    poses = results["analyze_orientations"]["orientations"]
    if support == "none" and any(variant.supports == "none" for variant in variants):
        poses = sorted(poses, key=lambda pose: pose["overhang_mm2"] > 1e-4)
    for pose in poses:
        eligible = [
            variant for variant in variants
            if variant.supports == "tree" or pose["overhang_mm2"] <= 1e-4
        ]
        if eligible:
            variant = min(eligible, key=lambda item: (
                support is not None and item.supports != support,
                abs(item.infill_pct - target) if target is not None else item.priority != priority,
                previous is not None and support is None and item.supports != previous["variant"]["supports"],
                item.supports == "tree",
            ))
            supports = "древовидные" if variant.supports == "tree" else "выключены"
            change = ""
            if previous:
                change = (
                    f" В предыдущем плане было {previous['variant']['infill_pct']}% заполнения "
                    f"и ориентация {previous['orientation']['id']}."
                )
            if percentage and target != variant.infill_pct:
                change += f" Для запроса {target}% выбрано ближайшее доступное заполнение."
            if support and variant.supports != support:
                change += " Запрошенный режим поддержек недоступен для выбранной ориентации."
            reasons = {
                "strength": "Больше материала во внутренних слоях и периметрах.",
                "quality": "Меньшая высота слоя помогает передать детали поверхности.",
                "speed": "Меньше проходов за счёт более высокого слоя и меньшего заполнения.",
                "balanced": "Средние значения высоты слоя и заполнения.",
            }
            layout = ""
            if "plate_count" in pose:
                layout = f" Размещено деталей: {pose['placed_count']}. Столов: {pose['plate_count']}."
            return {
                "orientation_id": pose["id"], "variant_id": variant.id,
                "rationale": f"Выбран вариант «{variant.id}» с заполнением {variant.infill_pct}%, "
                f"поддержки {supports}. Контакт со столом {pose['contact_mm2']:.1f} мм². "
                f"{reasons[variant.priority]} Ориентация выбрана по геометрической оценке.{layout}{change}",
            }
    raise WorkflowError("SUPPORT_REQUIRED", "Нет подходящего варианта профиля с поддержками.")


async def ask(client, messages, spec=None, tool_choice="auto"):
    data = {"model": os.environ["LLM_MODEL"], "messages": messages}
    if spec:
        choice = {"type": "function", "function": {"name": spec["function"]["name"]}} if tool_choice == "named" else "auto"
        data.update(tools=[spec], tool_choice=choice)
    try:
        response = await client.post("chat/completions", json=data)
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        if not isinstance(message, dict):
            raise ValueError("Invalid message object")
        return message
    except httpx2.TimeoutException as exc:
        raise WorkflowError("LLM_TIMEOUT", "Нейросеть не ответила за отведённое время.") from exc
    except (httpx2.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise WorkflowError("LLM_FAILED", "Провайдер LLM не вернул корректный ответ.") from exc


def summarize_plan(project):
    pose = project["orientation"]
    parts = pose.get("parts", [pose])
    return {
        **project,
        "orientation": {
            **{key: value for key, value in pose.items() if key not in {"parts", "unplaced", "model_to_plate"}},
            "plate_count": len({part.get("plate_id", 1) for part in parts}),
            "placed_count": len(parts),
            "unplaced_count": len(pose.get("unplaced", [])),
        },
    }


def worker_transport(job_id, revision):
    return StdioServerParameters(
        command=sys.executable,
        args=["-B", str(Path(__file__).with_name("mcp_worker.py"))],
        env={
            "AISLICE_JOB_ID": str(job_id), "JOBS_ROOT": str(JOBS),
            "AISLICE_REVISION": str(revision),
            "ORCA_SLICER_BIN": os.getenv("ORCA_SLICER_BIN", ""),
            **{key: os.environ[key] for key in PROGRAM_FILES_KEYS if key in os.environ},
        },
    )


async def call_worker(mcp, step, job_id, args):
    result = await mcp.call_tool(step, {**args, "job_id": str(job_id)})
    if result.is_error or not isinstance(result.structured_content, dict):
        raise WorkflowError("MCP_TOOL_FAILED", f"Ошибка инструмента {step}.")
    output = result.structured_content
    if "error" in output:
        raise WorkflowError(output["error"]["code"], output["error"]["message"])
    return output


async def slice_workflow(job_id, revision, plates):
    async with Client(worker_transport(job_id, revision), read_timeout_seconds=330) as mcp:
        results = []
        for plate in plates:
            started = perf_counter()
            data = await call_worker(mcp, "slice_model", job_id, {"plate_id": plate["id"]})
            results.append({**plate, **data, "processing_seconds": round(perf_counter() - started, 3)})
        metrics = {}
        for key in ("estimated_seconds", "filament_g", "filament_mm"):
            values = [entry["metrics"][key] for entry in results]
            metrics[key] = sum(values) if all(value is not None for value in values) else None
        warnings = [f"Стол №{entry['id']}. {entry['slice_warning']}" for entry in results if entry.get("slice_warning")]
        return {"plates": results, "metrics": metrics, **({"slice_warning": " ".join(warnings)} if warnings else {})}


async def run_workflow(job_id, folder, revision, prompt, progress, previous=None, history=()):
    profile_folder = folder / f"rev-{revision}" / "profile"
    profile = load_profile(profile_folder)
    transport = worker_transport(job_id, revision)
    mode = os.getenv("LLM_MODE", "local")
    enabled = mode in {"api", "local-api"}
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() if enabled else ""
    tool_choice = os.getenv("LLM_TOOL_CHOICE", "auto")
    if mode not in {"local", "api", "local-api"} or (
        enabled and not (base_url and os.getenv("LLM_MODEL", "").strip())
    ) or (mode == "api" and not api_key):
        raise WorkflowError("LLM_NOT_CONFIGURED", "Проверьте конфигурацию провайдера LLM.")
    if enabled and tool_choice not in {"auto", "named"}:
        raise WorkflowError("LLM_NOT_CONFIGURED", "LLM_TOOL_CHOICE должен иметь значение auto или named.")
    messages = [
        {"role": "system", "content": (
            "Помоги подготовить FDM-печать. Используй текущий инструмент. "
            "Выбирай только измеренные ориентации и утверждённые варианты. "
            "Для партии выбирай приоритет раскладки по пожеланиям пользователя. "
            "Координаты и зазоры для всех пластин вычисляет MCP, выбирай только возвращённый ID раскладки. "
            "Один профиль процесса и материал применяются ко всему проекту. "
            "Для нависаний нужен вариант с древовидными поддержками. "
            "Нагрузку указывай трёхмерным вектором в осях исходного STL. "
            "При правке сохраняй ранее заданное направление, если его не просят менять. "
            "Если направление неизвестно, используй [0,0,0]. "
            "Если точного процента заполнения нет в каталоге, выбери ближайший совместимый вариант и объясни это. "
            "Поясняй выбор по-русски и отмечай компромиссы. Каталог: "
            + json.dumps({
                "printer": profile.printer, "material": profile.material,
                "variants": [
                    {**variant.model_dump(exclude={"process"}), **process_summary(profile_folder, variant.id)}
                    for variant in profile.variants
                ],
            }, ensure_ascii=False)
        )},
        *[entry for entry in history if entry.get("content")],
        {"role": "user", "content": prompt},
    ]
    if previous:
        messages.insert(1, {"role": "system", "content": "Предыдущий план для сравнения: " +
            json.dumps(summarize_plan(previous), ensure_ascii=False)})
    outputs = {}
    timings = {}
    api_requests = 0
    headers = {"Authorization": "Bearer " + api_key} if enabled and api_key else {}
    async with (
        Client(transport, read_timeout_seconds=330) as mcp,
        httpx2.AsyncClient(
            base_url=base_url or "http://127.0.0.1", headers=headers, timeout=35, trust_env=mode == "api",
        ) as llm,
    ):
        tools = {tool.name: tool for tool in (await mcp.list_tools()).tools}
        for step in STEPS:
            progress(step)
            if enabled and step != "preview_model":
                tool = tools[step]
                schema = dict(tool.input_schema)
                schema["properties"] = {k: v for k, v in schema["properties"].items() if k != "job_id"}
                schema["required"] = [k for k in schema.get("required", []) if k != "job_id"]
                schema["additionalProperties"] = False
                spec = {"type": "function", "function": {
                    "name": step, "description": tool.description, "parameters": schema,
                }}
                api_requests += 1
                message = await ask(llm, messages, spec, tool_choice)
                try:
                    call, = message["tool_calls"]
                    if call["function"]["name"] != step:
                        raise ValueError("Unexpected tool")
                    args = json.loads(call["function"]["arguments"])
                    if not isinstance(args, dict) or args.keys() - schema["properties"].keys():
                        raise ValueError("Unexpected arguments")
                    call_id = call["id"]
                except (ValueError, KeyError, TypeError) as exc:
                    raise WorkflowError("LLM_TOOL_CALL", f"Некорректные аргументы этапа {step}.") from exc
                messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": [call]})
            else:
                args = local_arguments(step, outputs, profile.variants, prompt, previous)
            started = perf_counter()
            output = await call_worker(mcp, step, job_id, args)
            timings[step] = round(perf_counter() - started, 3)
            outputs[step] = output
            if enabled and step != "preview_model":
                messages.append({
                    "role": "tool", "tool_call_id": call_id,
                    "content": json.dumps(summarize_plan(output) if step == "set_parameters" else output,
                                          ensure_ascii=False),
                })
        project = outputs["set_parameters"]
        variant = project["variant"]
        message = project["rationale"] or (
            f"Из доступных вариантов выбран «{variant['id']}» с заполнением {variant['infill_pct']}%. "
            f"Выбранная ориентация даёт {project['orientation']['contact_mm2']:.1f} мм² контакта со столом."
        )
        if enabled:
            preview = outputs["preview_model"]
            brief = {**preview, "plates": [{"id": plate["id"], "instance_count": plate["instance_count"]}
                                           for plate in preview["plates"]]}
            messages.append({"role": "system", "content": json.dumps(brief, ensure_ascii=False)})
            messages.append({"role": "user", "content": "Объясни выбранные настройки и причины, отличия от предыдущего плана и риски. План ожидает подтверждения, нарезка ещё не началась."})
            try:
                api_requests += 1
                message = (await ask(llm, messages)).get("content") or message
            except WorkflowError:
                pass  # The selected parameters and output already exist.
    return {
        "message": message, "mode": mode, "geometry": outputs["inspect_model"],
        "project": outputs["set_parameters"], **outputs["preview_model"],
        "execution": {"api_requests": api_requests, "stage_seconds": timings},
    }
