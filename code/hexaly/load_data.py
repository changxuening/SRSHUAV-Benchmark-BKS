import numpy as np
import os

def nums_detec_new(lines):
    """适用于新数据文件：第一行给出目标数、无人机数；任务数来自各目标的子任务总数。"""
    data_lines = [line.strip() for line in lines if line.strip() and not line.startswith('#')]
    if not data_lines:
        raise ValueError("空数据文件")
    tokens = data_lines[0].split()
    if len(tokens) < 2:
        raise ValueError("第一行缺少无人机数或目标数")
    # 新布局：第一个数字=工件/目标数，第二个=无人机数
    num_target = int(tokens[0])
    num_uav = int(tokens[1])
    task_lines = data_lines[2:2 + num_target]
    num_task = 0
    for line in task_lines:
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"目标行格式错误: {line}")
        num_ops = int(parts[1])
        num_task += num_ops
    return num_target, num_uav, num_task


def nums_detec_old(lines):
    """适用于老数据文件的统计逻辑（保留，便于兼容）。第一行同样是目标数、无人机数。"""
    data_lines = [line.strip() for line in lines if not line.startswith('#') and line.strip()]
    tokens = data_lines[0].split()
    if len(tokens) < 2:
        raise ValueError("第一行缺少无人机数或目标数")
    # 新布局：第一个数字=工件/目标数，第二个=无人机数
    num_target = int(tokens[0])
    num_uav = int(tokens[1])
    target_info = list(map(int, data_lines[2].split()))
    idx = 0
    num_task = 0
    for _ in range(num_target):
        idx += 1
        task_count_on_target = target_info[idx]
        num_task += task_count_on_target
        idx += 1
        idx += task_count_on_target
        idx += (task_count_on_target - 1)
    return num_target, num_uav, num_task


def nums_detec(lines, new_format=False):
    return nums_detec_new(lines) if new_format else nums_detec_old(lines)


def _parse_target_line_new(line, num_uav, global_task_idx_start):
    parts = line.split()
    reward = float(parts[0])
    num_ops = int(parts[1])
    idx = 2
    ops = []
    rel_tw = {}
    proc_records = []  # (global_task_idx, machine_idx, time)
    for op_idx in range(num_ops):
        if idx >= len(parts):
            raise ValueError(f"子任务信息缺失: {line}")
        m_count = int(parts[idx]); idx += 1
        pairs = []
        for _ in range(m_count):
            mach = int(parts[idx]); t = float(parts[idx + 1]); idx += 2
            pairs.append((mach - 1, t))  # 转为0基
        delta = float(parts[idx]) if idx < len(parts) else 0.0
        idx += 1
        g_idx = global_task_idx_start + op_idx
        for mach_idx, t in pairs:
            if mach_idx < 0 or mach_idx >= num_uav:
                raise ValueError(f"机器编号超界: {mach_idx + 1}")
            proc_records.append((g_idx, mach_idx, t))
        if op_idx < num_ops - 1:
            rel_tw[(g_idx + 1, g_idx + 2)] = delta
        ops.append(op_idx + 1)  # 占位类型
    return reward, ops, rel_tw, proc_records


def load_ctsp_new(lines, num_target, num_uav, num_task):
    data_lines = [line.strip() for line in lines if line.strip() and not line.startswith('#')]
    uav_tokens = list(map(float, data_lines[1].split()))
    expected_len = 3 * num_uav
    if len(uav_tokens) != expected_len:
        raise ValueError(f"第二行长度应为 {expected_len}，实际 {len(uav_tokens)}")
    uav_costs = []
    uav_speeds = []
    max_flight_times = []
    idx = 0
    for _ in range(num_uav):
        cost = uav_tokens[idx]; speed = uav_tokens[idx + 1]; endurance = uav_tokens[idx + 2]
        idx += 3
        uav_costs.append(cost)
        uav_speeds.append(speed)
        max_flight_times.append(endurance)

    target_rewards = []
    target_task_chains = []
    task_to_target = []
    relative_time_windows = {}
    matrix_task_uav_feasible = np.zeros((num_task, num_uav), dtype=int)
    matrix_proce_time = np.full((num_task, num_uav), np.inf, dtype=float)

    global_task_idx = 0
    for t_idx in range(num_target):
        reward, ops, rel_tw, proc_records = _parse_target_line_new(data_lines[2 + t_idx], num_uav, global_task_idx)
        target_rewards.append(reward)
        target_task_chains.append(ops)
        task_to_target.extend([t_idx] * len(ops))
        relative_time_windows.update(rel_tw)
        for g_idx, m_idx, t in proc_records:
            matrix_task_uav_feasible[g_idx, m_idx] = 1
            matrix_proce_time[g_idx, m_idx] = t
        global_task_idx += len(ops)

    x_coords = list(map(float, data_lines[-2].split()))
    y_coords = list(map(float, data_lines[-1].split()))
    base_x, *target_x = x_coords
    base_y, *target_y = y_coords

    P_set = set()
    start = 1
    for chain in target_task_chains:
        for i in range(len(chain) - 1):
            P_set.add((start + i, start + i + 1))
        start += len(chain)

    return {
        'matrix_task_uav_feasible': matrix_task_uav_feasible,
        'matrix_proce_time': matrix_proce_time,
        'task_to_target': np.array(task_to_target),
        'uav_costs': np.array(uav_costs),
        'max_flight_times': np.array(max_flight_times),
        'uav_speeds': np.array(uav_speeds),
        'target_rewards': np.array(target_rewards),
        'base_x': base_x,
        'base_y': base_y,
        'target_x': np.array(target_x),
        'target_y': np.array(target_y),
        'relative_time_windows': relative_time_windows,
        'target_task_chains': target_task_chains,
        'P_set': P_set,
    }


def load_ctsp_old(lines, num_target, num_uav, num_task):
    """适用于老数据文件的解析逻辑（原样保留）。"""
    data_lines = [line.strip() for line in lines if not line.startswith('#') and line.strip()]
    uav_info = list(map(float, data_lines[1].split()))
    target_info = list(map(float, data_lines[2].split()))
    uav_speeds = list(map(float, data_lines[3].split()))
    max_flight_times = list(map(float, data_lines[4].split()))
    x_coords = list(map(float, data_lines[6].split()))
    y_coords = list(map(float, data_lines[7].split()))

    uav_costs = []
    uav_capabilities = []
    uav_capability_times = []

    idx = 0
    for _ in range(num_uav):
        cost = uav_info[idx]; idx += 1
        num_functions = int(uav_info[idx]); idx += 1
        capabilities = []
        cap_times = {}
        for _ in range(num_functions):
            task_type = int(uav_info[idx]); idx += 1
            task_time = uav_info[idx]; idx += 1
            capabilities.append(task_type)
            cap_times[task_type] = task_time
        uav_costs.append(cost)
        uav_capabilities.append(capabilities)
        uav_capability_times.append(cap_times)

    target_rewards = []
    target_task_chains = []
    task_to_target = []
    relative_time_windows = {}

    task_global_idx_start = 0
    idx = 0
    for target_idx in range(num_target):
        reward = target_info[idx]; idx += 1
        num_tasks_on_target = int(target_info[idx]); idx += 1
        tasks = [int(t) for t in target_info[idx:idx + num_tasks_on_target]]; idx += num_tasks_on_target
        num_delays = num_tasks_on_target - 1
        delays = target_info[idx:idx + num_delays] if num_delays > 0 else []
        idx += num_delays
        target_rewards.append(reward)
        target_task_chains.append(tasks)
        task_to_target.extend([target_idx] * num_tasks_on_target)
        for i in range(len(delays)):
            prev_task_global_idx = task_global_idx_start + i + 1
            next_task_global_idx = task_global_idx_start + i + 2
            relative_time_windows[(prev_task_global_idx, next_task_global_idx)] = delays[i]
        task_global_idx_start += num_tasks_on_target

    matrix_task_uav_feasible = np.zeros((num_task, num_uav), dtype=int)
    matrix_proce_time = np.full((num_task, num_uav), np.inf, dtype=float)

    task_idx = 0
    for tasks in target_task_chains:
        for task_type in tasks:
            for uav_idx in range(num_uav):
                specific_time = uav_capability_times[uav_idx].get(task_type)
                if specific_time is not None:
                    matrix_task_uav_feasible[task_idx, uav_idx] = 1
                    matrix_proce_time[task_idx, uav_idx] = specific_time
            task_idx += 1

    P_set = set()
    global_task_start_index = 1
    for chain in target_task_chains:
        num_tasks_in_chain = len(chain)
        if num_tasks_in_chain > 1:
            for i in range(num_tasks_in_chain - 1):
                predecessor_task = global_task_start_index + i
                successor_task = global_task_start_index + i + 1
                P_set.add((predecessor_task, successor_task))
        global_task_start_index += num_tasks_in_chain

    target_x = x_coords[1:]
    target_y = y_coords[1:]
    base_x = x_coords[0]
    base_y = y_coords[0]

    return {
        'matrix_task_uav_feasible': matrix_task_uav_feasible,
        'matrix_proce_time': matrix_proce_time,
        'task_to_target': np.array(task_to_target),
        'uav_costs': np.array(uav_costs),
        'max_flight_times': np.array(max_flight_times),
        'uav_speeds': np.array(uav_speeds),
        'target_rewards': np.array(target_rewards),
        'base_x': base_x,
        'base_y': base_y,
        'target_x': np.array(target_x),
        'target_y': np.array(target_y),
        'relative_time_windows': relative_time_windows,
        'target_task_chains': target_task_chains,
        'P_set': P_set
    }


def load_ctsp(lines, num_target, num_uav, num_task, new_format=False):
    return load_ctsp_new(lines, num_target, num_uav, num_task) if new_format else load_ctsp_old(lines, num_target, num_uav, num_task)


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'instances', 'new-test-data.txt')
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    num_target, num_uav, num_task = nums_detec(lines, new_format=True)
    data = load_ctsp(lines, num_target, num_uav, num_task, new_format=True)
    print(f"Parsed new-format data: targets={num_target}, uavs={num_uav}, tasks={num_task}")
    print(f"matrix_proce_time shape: {data['matrix_proce_time'].shape}")
