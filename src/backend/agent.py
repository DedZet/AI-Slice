"""Bridge a Chat Completions tool request to the job-scoped MCP process."""
import asyncio
import json
import os
import re
import sys
import socket
import ssl
from pathlib import Path
from time import perf_counter

import httpx2
from jsonschema import Draft202012Validator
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


HTTP_FAILURES = {
    400: ("BAD_REQUEST", "Провайдер отклонил параметры запроса."),
    401: ("AUTH", "Провайдер отклонил авторизацию. Проверьте ключ API."),
    402: ("BILLING", "Провайдер требует оплату. Проверьте баланс и биллинг."),
    403: ("ACCESS", "Доступ запрещён. Проверьте права ключа на каталог и модель."),
    404: ("NOT_FOUND", "Адрес API или модель не найдены."),
    413: ("REQUEST_SIZE", "Запрос превышает допустимый размер."),
    422: ("VALIDATION", "Провайдер отклонил структуру запроса."),
    429: ("LIMIT", "Достигнут лимит запросов или квота провайдера."),
}


def provider_failure(response):
    status = response.status_code
    default = ("SERVER", "Ошибка сервера провайдера.") if status >= 500 else ("HTTP", "Провайдер отклонил запрос.")
    code, description = HTTP_FAILURES.get(status, default)
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error", body) if isinstance(body, dict) else {}
    error = error if isinstance(error, dict) else {}
    # Only emit short machine identifiers. Provider prose may echo prompts or credentials.
    secret = os.getenv("LLM_API_KEY", "").strip()
    details = []
    for label, value in (("Код провайдера", error.get("code")), ("ID запроса", response.headers.get("x-request-id"))):
        if isinstance(value, (int, str)) and re.fullmatch(r"[a-zA-Z0-9._:-]{1,100}", str(value)):
            if not secret or secret not in str(value):
                details.append(f"{label}: {value}.")
    reason = str(error.get("message", "")).lower()
    if status in {400, 413, 422}:
        if "context_length_exceeded" == error.get("code") or "maximum context length" in reason:
            code, description = "CONTEXT", "Превышено допустимое окно контекста модели."
        elif ("tool_choice" in reason or "tool choice" in reason) and any(
            term in reason for term in ("unsupported", "not supported", "does not support", "invalid")
        ):
            code, description = "TOOL_CHOICE", "Провайдер отклонил режим выбора функции. Проверьте LLM_TOOL_CHOICE."
    return WorkflowError("LLM_" + code, " ".join([f"HTTP {status}.", description, *details]))


def connection_causes(exc):
    visited = set()
    while exc and id(exc) not in visited:
        visited.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def interrupted_handshake(exc):
    causes = list(connection_causes(exc))
    if any(isinstance(c, ssl.SSLCertVerificationError) for c in causes):
        return False
    return isinstance(exc, httpx2.ConnectTimeout) or any(
        isinstance(c, (ssl.SSLEOFError, ConnectionResetError)) or
        getattr(c, "reason", None) == "UNEXPECTED_EOF_WHILE_READING" for c in causes
    )


async def ask(client, messages, spec=None, tool_choice="auto"):
    data = {"model": os.environ["LLM_MODEL"], "messages": messages}
    if spec:
        choice = {"type": "function", "function": {"name": spec["function"]["name"]}} if tool_choice == "named" else "auto"
        data.update(tools=[spec], tool_choice=choice)
    try:
        for attempt in range(2):
            try:
                response = await client.post("chat/completions", json=data)
                break
            except (httpx2.ConnectTimeout, httpx2.ConnectError) as first:
                # Connection setup failed before the HTTP request was sent.
                if attempt or not interrupted_handshake(first):
                    raise
                await asyncio.sleep(.5)
    except httpx2.TimeoutException as exc:
        phases = {httpx2.ConnectTimeout: "установление соединения", httpx2.ReadTimeout: "чтение ответа",
                  httpx2.WriteTimeout: "отправка запроса", httpx2.PoolTimeout: "ожидание свободного соединения"}
        raise WorkflowError("LLM_TIMEOUT", f"Истекло время ожидания: {phases.get(type(exc), 'обращение к API')}.") from exc
    except httpx2.HTTPError as exc:
        system_error = None
        for cause in connection_causes(exc):
            if isinstance(cause, ssl.SSLCertVerificationError):
                reason = getattr(cause, "verify_message", None) or "ошибка проверки сертификата"
                number = getattr(cause, "verify_code", None)
                detail = f"{reason} (код {number})" if number is not None else reason
                raise WorkflowError("LLM_TLS_CERT", f"Ошибка проверки сертификата TLS: {detail}.") from exc
            if isinstance(cause, ssl.SSLError):
                reason = getattr(cause, "reason", None) or type(cause).__name__
                raise WorkflowError("LLM_TLS", f"Сбой защищённого соединения с API ({reason}). Возможная причина — VPN.") from exc
            if isinstance(cause, socket.gaierror):
                raise WorkflowError("LLM_DNS", "DNS не смог определить адрес сервера API.") from exc
            if isinstance(cause, OSError):
                system_error = getattr(cause, "winerror", None) or cause.errno or system_error
        detail = f"{type(exc).__name__}, код ОС {system_error}" if system_error else type(exc).__name__
        if isinstance(exc, httpx2.ConnectError):
            raise WorkflowError("LLM_CONNECT", f"Не удалось установить соединение с API ({detail}).") from exc
        raise WorkflowError("LLM_NETWORK", f"Сбой обмена с API ({detail}).") from exc
    if not response.is_success:
        raise provider_failure(response)
    try:
        body = response.json()
    except ValueError as exc:
        raise WorkflowError("LLM_INVALID_JSON", f"HTTP {response.status_code}. Тело ответа не является JSON.") from exc
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise WorkflowError("LLM_RESPONSE_FORMAT", "В ответе API отсутствует ожидаемый элемент choices[0].")
    item = choices[0]
    if item.get("finish_reason") == "length":
        raise WorkflowError("LLM_TRUNCATED", "Провайдер прервал генерацию по лимиту длины ответа.")
    if item.get("finish_reason") == "content_filter":
        raise WorkflowError("LLM_FILTER", "Провайдер остановил генерацию фильтром содержимого.")
    message = item.get("message")
    if not isinstance(message, dict):
        raise WorkflowError("LLM_RESPONSE_FORMAT", "В ответе API отсутствует объект choices[0].message.")
    if not spec and (not isinstance(message.get("content"), str) or not message["content"].strip()):
        raise WorkflowError("LLM_EMPTY_TEXT", "В ответе модели отсутствует текст пояснения.")
    return message


def tool_arguments(message, step, schema):
    calls = message.get("tool_calls")
    if not calls:
        raise WorkflowError("LLM_NO_TOOL", f"Модель ответила без вызова {step}. Проверьте поддержку вызовов функций.")
    if not isinstance(calls, list) or len(calls) != 1:
        raise WorkflowError("LLM_TOOL_COUNT", f"Ожидался один вызов {step}.")
    call = calls[0]
    if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
        raise WorkflowError("LLM_TOOL_FORMAT", "В вызове функции отсутствует идентификатор.")
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") != step:
        raise WorkflowError("LLM_WRONG_TOOL", f"Имя вызванной функции не совпало с ожидаемым {step}.")
    try:
        args = json.loads(function.get("arguments"))
    except (ValueError, TypeError) as exc:
        raise WorkflowError("LLM_ARGUMENTS_JSON", "Аргументы вызова функции не являются корректным JSON.") from exc
    issue = next(Draft202012Validator(schema).iter_errors(args), None)
    if issue is not None:
        if issue.validator == "required" and isinstance(args, dict):
            missing = [k for k in schema["required"] if k not in args]
            raise WorkflowError("LLM_ARGUMENTS_SCHEMA", "Отсутствуют обязательные параметры: " + ", ".join(missing) + ".")
        field = next((name for name in issue.path if name in schema["properties"]), None)
        place = f" в поле {field}" if field else ""
        raise WorkflowError("LLM_ARGUMENTS_SCHEMA", f"Аргументы функции нарушают правило {issue.validator}{place}.")
    return call, args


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


async def run_workflow(job_id, folder, revision, prompt, progress, previous=None, history=(), copies_only=False):
    profile_folder = folder / f"rev-{revision}" / "profile"
    profile = load_profile(profile_folder)
    transport = worker_transport(job_id, revision)
    mode = os.getenv("LLM_MODE", "local")
    enabled = mode in {"api", "local-api"} and not copies_only
    if enabled:
        progress("configure_llm")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() if enabled else ""
    tool_choice = os.getenv("LLM_TOOL_CHOICE", "auto")
    if mode not in {"local", "api", "local-api"}:
        raise WorkflowError("LLM_NOT_CONFIGURED", "Неизвестный LLM_MODE. Выберите local, api или local-api.")
    if enabled:
        missing = [key for key in ("LLM_BASE_URL", "LLM_MODEL") if not os.getenv(key, "").strip()]
        if mode == "api" and not api_key:
            missing.append("LLM_API_KEY")
        if missing:
            raise WorkflowError("LLM_NOT_CONFIGURED", "Не заданы настройки: " + ", ".join(missing) + ".")
        try:
            url = httpx2.URL(base_url)
            if url.scheme not in {"http", "https"} or not url.host:
                raise ValueError()
        except (ValueError, httpx2.InvalidURL) as exc:
            raise WorkflowError("LLM_ENDPOINT", "В LLM_BASE_URL требуется полный HTTP(S)-адрес API.") from exc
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
                    call, args = tool_arguments(message, step, schema)
                except WorkflowError as error:
                    if error.code != "LLM_WRONG_TOOL":
                        raise
                    correction = {"role": "user", "content": f"Сейчас вызови только функцию {step}, указанную в tools."}
                    api_requests += 1
                    message = await ask(llm, [*messages, correction], spec, tool_choice)
                    call, args = tool_arguments(message, step, schema)
                call_id = call["id"]
                messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": [call]})
            elif copies_only:
                args = {}
                if step == "analyze_orientations":
                    args = {"load_model_xyz": previous["load_model_xyz"], "priority": previous.get("layout_priority", "balanced")}
                elif step == "set_parameters":
                    variant = previous["variant"]
                    poses = outputs["analyze_orientations"]["orientations"]
                    pose = next((p for p in poses if variant["supports"] == "tree" or p["overhang_mm2"] <= 1e-4), None)
                    if pose is None:
                        raise WorkflowError("SUPPORT_REQUIRED", "При новом количестве деталей нужны поддержки. Измените настройки печати.")
                    args = {"orientation_id": pose["id"], "variant_id": variant["id"],
                            "rationale": "Раскладка пересчитана для нового количества экземпляров. Настройки печати сохранены."}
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
        explanation_warning = None
        if enabled:
            progress("explain_plan")
            preview = outputs["preview_model"]
            brief = {**preview, "plates": [{"id": plate["id"], "instance_count": plate["instance_count"]}
                                           for plate in preview["plates"]]}
            messages.append({"role": "system", "content": json.dumps(brief, ensure_ascii=False)})
            messages.append({"role": "user", "content": "Кратко объясни выбранные настройки и причины. Начни с одного предложения об итоге. Затем используй короткие разделы с заголовками ## и по 1–3 пункта с новой строки. Пиши об изменениях только при наличии предыдущего плана. Укажи существенные риски и что проверить. Используй понятные названия вместо внутренних полей. План ожидает подтверждения, нарезка ещё не началась."})
            try:
                api_requests += 1
                message = (await ask(llm, messages)).get("content") or message
            except WorkflowError as exc:
                explanation_warning = f"План подготовлен. Ошибка при получении пояснения: {exc} ({exc.code})"
    return {
        "message": message, "mode": mode, "geometry": outputs["inspect_model"],
        "project": outputs["set_parameters"], **outputs["preview_model"],
        **({"explanation_warning": explanation_warning} if explanation_warning else {}),
        "execution": {"api_requests": api_requests, "stage_seconds": timings},
    }
