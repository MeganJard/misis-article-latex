"""Hard / paraphrased colloquial Russian operator queries (20 scenarios)
for testing retrieval robustness beyond lexical keyword overlap."""

from __future__ import annotations

HARD_SCENARIOS: list[dict] = [
    {
        "id": "H01",
        "query": "Покажи карточку с номинальными параметрами центробежного насоса из второго цеха",
        "target_tools": ["get_asset_passport"],
        "hops": 1,
    },
    {
        "id": "H02",
        "query": "Выгрузи архив замеров с измерительных каналов компрессора AST-1042 за двое суток",
        "target_tools": ["fetch_telemetry_series"],
        "hops": 2,
    },
    {
        "id": "H03",
        "query": "Агрегат сильно гудит на высоких оборотах, разложи сигнал по частотам для поиска дефекта опоры",
        "target_tools": ["run_vibration_fft"],
        "hops": 3,
    },
    {
        "id": "H04",
        "query": "Машина работает с рывками — определи вероятный механизм поломки по матрице отказов",
        "target_tools": ["classify_fault_mode"],
        "hops": 3,
    },
    {
        "id": "H05",
        "query": "Корпус компрессора стал слишком горячим, оцени плавный рост нагрева за смену",
        "target_tools": ["check_thermal_drift"],
        "hops": 3,
    },
    {
        "id": "H06",
        "query": "Заведи задание слесарям на починку насоса AST-2010 и закрепи свободного исполнителя",
        "target_tools": ["assign_technician"],
        "hops": 2,
    },
    {
        "id": "H07",
        "query": "Подбери удобный интервал простоя технологической цепочки для ремонта турбины",
        "target_tools": ["schedule_maintenance_window"],
        "hops": 3,
    },
    {
        "id": "H08",
        "query": "Отложи нужные роликовые опоры на складе под предстоящее обслуживание насоса",
        "target_tools": ["reserve_spare_part"],
        "hops": 2,
    },
    {
        "id": "H09",
        "query": "На складе кончились торцовые манжеты — надо срочно докупить партию у поставщика",
        "target_tools": ["create_purchase_request"],
        "hops": 2,
    },
    {
        "id": "H10",
        "query": "Прикинь во сколько обойдётся восстановление компрессора с учётом комплектующих",
        "target_tools": ["estimate_repair_cost"],
        "hops": 2,
    },
    {
        "id": "H11",
        "query": "Выпиши разрешение на опасные работы по ремонту насоса и выбери ответственного",
        "target_tools": ["issue_safety_permit"],
        "hops": 2,
    },
    {
        "id": "H12",
        "query": "Обесточь компрессор, повесь замки и убедись в отсутствии остаточного напряжения",
        "target_tools": ["verify_loto_lockout"],
        "hops": 3,
    },
    {
        "id": "H13",
        "query": "Турбина перегревается — надо штатно заглушить установку с соблюдением всех правил охраны труда",
        "target_tools": ["execute_equipment_shutdown"],
        "hops": 4,
    },
    {
        "id": "H14",
        "query": "Показания манометра уплыли от нуля, нужно подстроить измерительный прибор с допуском",
        "target_tools": ["calibrate_sensor"],
        "hops": 3,
    },
    {
        "id": "H15",
        "query": "Произошла утечка масла на насосе, зафиксируй ЧП и срочно подними тревогу руководству",
        "target_tools": ["escalate_critical_alert"],
        "hops": 2,
    },
    {
        "id": "H16",
        "query": "Оцени, сколько часов агрегат ещё сможет отработать до предельного износа",
        "target_tools": ["predict_remaining_useful_life"],
        "hops": 3,
    },
    {
        "id": "H17",
        "query": "Пересчитай оптимальную частоту плановых ремонтов насоса по износу и статистике поломок",
        "target_tools": ["optimize_pm_interval"],
        "hops": 4,
    },
    {
        "id": "H18",
        "query": "Выдай кладовщиком ранее отложенную деталь закреплённому мастеру",
        "target_tools": ["issue_reserved_part"],
        "hops": 3,
    },
    {
        "id": "H19",
        "query": "Подготовь комплект документов для проверки инспекцией по прошлым ремонтам турбины",
        "target_tools": ["export_compliance_audit"],
        "hops": 3,
    },
    {
        "id": "H20",
        "query": "Ремонт закончен — проверь обкатку, сними защитные замки и выведи машину обратно на режим",
        "target_tools": ["execute_equipment_restart"],
        "hops": 4,
    },
]


def resolve_hard_scenarios(req_graph: dict[str, list[str]]) -> list[dict]:
    """Expand each hard scenario's target_tools into its exact transitive prerequisite closure."""
    resolved = []
    for sc in HARD_SCENARIOS:
        closure: set[str] = set()
        stack = list(sc["target_tools"])
        while stack:
            cur = stack.pop()
            if cur in closure:
                continue
            closure.add(cur)
            for pre in req_graph.get(cur, []):
                if pre not in closure:
                    stack.append(pre)
        resolved.append({
            "id": sc["id"],
            "query": sc["query"],
            "target_tools": list(sc["target_tools"]),
            "required_tools": sorted(closure),
            "hops": sc["hops"],
        })
    return resolved
