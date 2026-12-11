import numpy as np

try:
    from utils.travel_time import get_subtask_flight_time_matrix
except ImportError:
    get_subtask_flight_time_matrix = None


def translate_encoding(encoding, data, flight_time_matrix=None, H=3600):
    """
    按论文中的动态解码流程，将三维编码 (T, A, P) 转换为具体调度结果。

    编码语义：
    - T: 目标选择向量，T[i]=1 表示目标 i+1 被选中；
    - A: 按“激活子任务的链式顺序”排列的分配向量，
         即对每个被选中的目标按子任务顺序展开，A[pos] 给出 active_tasks[pos] 的 UAV；
    - P: 优先级序列，存储目标 ID。通过统计某目标在 P 中的第 r 次出现，
         对应其第 r 个链式子任务 (i,r)。

    Args:
        encoding (tuple): (target_selection, task_assignment, task_schedule_priorities)
        data (dict): 数据字典。
        flight_time_matrix (np.ndarray|None): 预计算的飞行时间矩阵 [uav, node, node]，点代表子任务而非地点
        H (float): 规划视野上限，默认 3600。

    Returns:
        dict: {
            'is_feasible': bool,
            'violation': dict|None,
            'schedule_details': dict|None
        }
    """
    target_selection, task_assignment, task_schedule_priorities = encoding

    num_uav = len(data['uav_costs'])
    num_targets = len(data['target_rewards'])
    num_total_tasks = len(data['task_to_target'])

    # 若未给定飞行时间矩阵，则尝试按数据生成
    if flight_time_matrix is None:
        if get_subtask_flight_time_matrix is None:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': '缺少 flight_time_matrix 且无法导入计算函数'
                },
                'schedule_details': None
            }
        flight_time_matrix = get_subtask_flight_time_matrix(data)

    # 1) 建立目标ID -> 子任务全局索引映射（完整映射，不看 T）
    target_subtask_globals = {i + 1: [] for i in range(num_targets)}
    task_idx_counter = 0
    for i in range(num_targets):
        num_tasks_on_target = len(data['target_task_chains'][i])
        for j in range(num_tasks_on_target):
            target_subtask_globals[i + 1].append(task_idx_counter + j)
        task_idx_counter += num_tasks_on_target

    # 1.5) 根据 T 重建“激活子任务”的 canonical 顺序，并建立 global_task_idx -> A 下标映射
    active_tasks = []
    for tid in range(1, num_targets + 1):
        if target_selection[tid - 1] == 1:
            active_tasks.extend(target_subtask_globals[tid])

    num_active_tasks = len(active_tasks)
    if num_active_tasks == 0:
        task_start_times = np.full(num_total_tasks, -1.0)
        task_completion_times = np.full(num_total_tasks, -1.0)
        task_arrival_times = np.full(num_total_tasks, -1.0)
        uav_paths = {i: [] for i in range(num_uav)}
        schedule_details = {
            'task_start_times': task_start_times,
            'task_completion_times': task_completion_times,
            'task_arrival_times': task_arrival_times,
            'uav_paths': uav_paths,
            'uav_missions': uav_paths,
            'uav_departure_times': {},
            'uav_return_info': {},
        }
        return {
            'is_feasible': True,
            'violation': None,
            'schedule_details': schedule_details
        }

    if len(task_assignment) != num_active_tasks:
        return {
            'is_feasible': False,
            'violation': {
                'type': 'ENCODING',
                'detail': f'分配序列长度 ({len(task_assignment)}) 与激活子任务数 ({num_active_tasks}) 不一致'
            },
            'schedule_details': None
        }

    if len(task_schedule_priorities) != num_active_tasks:
        return {
            'is_feasible': False,
            'violation': {
                'type': 'ENCODING',
                'detail': f'优先级序列长度 ({len(task_schedule_priorities)}) 与激活子任务数 ({num_active_tasks}) 不一致'
            },
            'schedule_details': None
        }

    # global_task_idx -> A 下标
    global_task_to_Apos = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}

    # 2) 先把 P 映射成“固定任务序列 + 固定A分配”，再统一做可等待时序求解
    target_occurrence_counter = {i + 1: 0 for i in range(num_targets)}
    num_required_tasks = num_active_tasks
    decoded_task_seq = []   # 按 P 顺序的 global_task_idx
    decoded_uav_seq = []    # 与 decoded_task_seq 对齐的 0-based uav_idx

    for target_id in task_schedule_priorities:
        if target_id < 1 or target_id > num_targets:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'优先级序列包含非法目标ID {target_id}',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }
        if target_selection[target_id - 1] == 0:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'优先级序列包含未选中的目标ID {target_id}',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }

        subtask_index = target_occurrence_counter.get(target_id, 0)
        try:
            global_task_idx = target_subtask_globals[target_id][subtask_index]
        except IndexError:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'目标ID {target_id} 出现次数超过子任务数',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }
        target_occurrence_counter[target_id] = subtask_index + 1

        a_pos = global_task_to_Apos.get(global_task_idx, None)
        if a_pos is None:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'子任务索引 {global_task_idx + 1} 在分配序列中未找到对应位置',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }

        uav_assigned_idx = task_assignment[a_pos] - 1
        if uav_assigned_idx < 0 or uav_assigned_idx >= num_uav:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'分配了无效的UAV ID {uav_assigned_idx + 1}',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }
        if data['matrix_task_uav_feasible'][global_task_idx, uav_assigned_idx] == 0:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'CAPABILITY',
                    'detail': f'UAV {uav_assigned_idx + 1} 无法执行任务 {global_task_idx + 1}',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }

        decoded_task_seq.append(global_task_idx)
        decoded_uav_seq.append(uav_assigned_idx)

    # 4) 子任务覆盖完整性检查
    for t_id in range(1, num_targets + 1):
        if target_selection[t_id - 1] == 1:
            expected_subtasks = len(target_subtask_globals[t_id])
            used_subtasks = target_occurrence_counter[t_id]
            if used_subtasks != expected_subtasks:
                return {
                    'is_feasible': False,
                    'violation': {
                        'type': 'ENCODING',
                        'detail': (
                            f'目标ID {t_id} 子任务覆盖不完整: '
                            f'期望 {expected_subtasks} 个, 实际 {used_subtasks} 个'
                        )
                    },
                    'schedule_details': None
                }

    # 5) 基于“可等待时序”统一求解 start/completion（固定任务分配与执行顺序）
    # 将 active 任务压缩到局部索引，构建差分约束：
    # S_v >= S_u + lag
    # 其中时间窗上界 S_succ <= C_pred + Δ 转换为
    # S_pred >= S_succ - (p_pred + Δ)
    local_count = len(decoded_task_seq)
    local_of_global = {g: i for i, g in enumerate(decoded_task_seq)}
    if len(local_of_global) != local_count:
        return {
            'is_feasible': False,
            'violation': {
                'type': 'ENCODING',
                'detail': 'P 序列映射后出现重复任务',
                'scheduled_count': 0,
                'num_required_tasks': num_required_tasks
            },
            'schedule_details': None
        }

    proc_local = np.zeros(local_count, dtype=float)
    for i, g_idx in enumerate(decoded_task_seq):
        uav_idx = decoded_uav_seq[i]
        proc_local[i] = float(data['matrix_proce_time'][g_idx, uav_idx])

    # 每架 UAV 的任务顺序（由 P 决定）
    uav_route_local = {u: [] for u in range(num_uav)}
    for i, uav_idx in enumerate(decoded_uav_seq):
        uav_route_local[uav_idx].append(i)

    base_lb = np.zeros(local_count, dtype=float)  # S_i >= base_lb_i
    edges = []  # (u, v, lag)

    # 同机顺序约束 + 首任务出发非负约束
    for uav_idx in range(num_uav):
        route = uav_route_local[uav_idx]
        if not route:
            continue
        first_local = route[0]
        first_global = decoded_task_seq[first_local]
        first_node = first_global + 1
        base_lb[first_local] = max(base_lb[first_local], float(flight_time_matrix[uav_idx, 0, first_node]), 0.0)

        for r in range(1, len(route)):
            prev_local = route[r - 1]
            curr_local = route[r]
            prev_global = decoded_task_seq[prev_local]
            curr_global = decoded_task_seq[curr_local]
            prev_node = prev_global + 1
            curr_node = curr_global + 1
            lag = proc_local[prev_local] + float(flight_time_matrix[uav_idx, prev_node, curr_node])
            edges.append((prev_local, curr_local, lag))

    # 前序与相对时间窗约束
    for pred_task_1b, succ_task_1b in data['P_set']:
        pred_global = pred_task_1b - 1
        succ_global = succ_task_1b - 1
        if pred_global not in local_of_global or succ_global not in local_of_global:
            continue
        pred_local = local_of_global[pred_global]
        succ_local = local_of_global[succ_global]

        # lower: S_succ >= C_pred = S_pred + p_pred
        edges.append((pred_local, succ_local, proc_local[pred_local]))

        # upper: S_succ <= C_pred + Δ  ->  S_pred >= S_succ - (p_pred + Δ)
        time_window_key = (pred_task_1b, succ_task_1b)
        if time_window_key in data['relative_time_windows']:
            delta = float(data['relative_time_windows'][time_window_key])
            edges.append((succ_local, pred_local, -(proc_local[pred_local] + delta)))

    # Bellman-Ford (max-relaxation) 求满足所有下界约束的最小解；
    # 若第 n 轮仍可更新，则存在正环 => 无可行时序。
    start_local = base_lb.copy()
    updated = False
    for _ in range(local_count):
        updated = False
        for u, v, lag in edges:
            cand = start_local[u] + lag
            if cand > start_local[v] + 1e-9:
                start_local[v] = cand
                updated = True
        if not updated:
            break
    if updated:
        return {
            'is_feasible': False,
            'violation': {
                'type': 'DEADLOCK',
                'detail': 'Temporal constraints form an infeasible cycle under fixed (T,A,P).',
                'scheduled_count': 0,
                'num_required_tasks': num_required_tasks
            },
            'schedule_details': None
        }

    # 回填全局时间数组
    task_start_times = np.full(num_total_tasks, -1.0)
    task_completion_times = np.full(num_total_tasks, -1.0)
    task_arrival_times = np.full(num_total_tasks, -1.0)
    for i, g_idx in enumerate(decoded_task_seq):
        s = float(start_local[i])
        c = s + proc_local[i]
        task_start_times[g_idx] = s
        task_completion_times[g_idx] = c

    # 基于求得的 start/completion 计算到达、路径、出发/返航，并做资源与时域检查
    uav_paths = {i: [] for i in range(num_uav)}
    uav_departure_times = {}
    uav_return_info = {}
    uav_total_flight_time = np.zeros(num_uav)
    uav_total_processing_time = np.zeros(num_uav)

    for uav_idx in range(num_uav):
        route = uav_route_local[uav_idx]
        if not route:
            continue

        first_local = route[0]
        first_global = decoded_task_seq[first_local]
        first_node = first_global + 1
        flight_from_base = float(flight_time_matrix[uav_idx, 0, first_node])
        first_start = float(task_start_times[first_global])
        departure_time = first_start - flight_from_base
        if departure_time < -1e-5:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENCODING',
                    'detail': f'UAV {uav_idx + 1} departure time becomes negative.',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }
        departure_time = max(0.0, departure_time)
        uav_departure_times[uav_idx + 1] = departure_time

        prev_node = 0
        prev_completion = departure_time
        for local_idx in route:
            g_idx = decoded_task_seq[local_idx]
            node = g_idx + 1
            travel = float(flight_time_matrix[uav_idx, prev_node, node])
            arrival = prev_completion + travel
            start_t = float(task_start_times[g_idx])
            if start_t + 1e-5 < arrival:
                return {
                    'is_feasible': False,
                    'violation': {
                        'type': 'DEADLOCK',
                        'detail': f'UAV {uav_idx + 1} temporal inconsistency at task {g_idx + 1}.',
                        'scheduled_count': 0,
                        'num_required_tasks': num_required_tasks
                    },
                    'schedule_details': None
                }
            task_arrival_times[g_idx] = arrival
            uav_paths[uav_idx].append(g_idx)
            uav_total_flight_time[uav_idx] += travel
            uav_total_processing_time[uav_idx] += proc_local[local_idx]
            prev_node = node
            prev_completion = float(task_completion_times[g_idx])

        last_global = decoded_task_seq[route[-1]]
        last_node = last_global + 1
        return_flight = float(flight_time_matrix[uav_idx, last_node, 0])
        uav_total_flight_time[uav_idx] += return_flight
        return_time = float(task_completion_times[last_global]) + return_flight

        total_energy_drain = float(uav_total_flight_time[uav_idx] + uav_total_processing_time[uav_idx])
        if total_energy_drain > float(data['max_flight_times'][uav_idx]) + 1e-5:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'ENDURANCE',
                    'detail': {
                        'uav': uav_idx + 1,
                        'task': last_global + 1,
                        'total_energy_drain': total_energy_drain,
                        'max_endurance': float(data['max_flight_times'][uav_idx])
                    },
                    'scheduled_count': max(0, num_required_tasks - 1),
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }

        if return_time > H + 1e-5:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'PLANNING_HORIZON',
                    'detail': {
                        'uav': uav_idx + 1,
                        'task': last_global + 1,
                        'return_time': return_time,
                        'H': H
                    },
                    'scheduled_count': max(0, num_required_tasks - 1),
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }

        uav_return_info[uav_idx + 1] = {'status': 'Success', 'return_time': return_time}

    # 最终前序与时间窗一致性检查（理论上由约束已保证）
    for pred_task_1b, succ_task_1b in data['P_set']:
        pred_global = pred_task_1b - 1
        succ_global = succ_task_1b - 1
        if pred_global not in local_of_global or succ_global not in local_of_global:
            continue
        pred_c = float(task_completion_times[pred_global])
        succ_s = float(task_start_times[succ_global])
        actual_delay = succ_s - pred_c
        if actual_delay < -1e-5:
            return {
                'is_feasible': False,
                'violation': {
                    'type': 'DEADLOCK',
                    'detail': f'Precedence violated: task {succ_task_1b} starts before task {pred_task_1b} completes.',
                    'scheduled_count': 0,
                    'num_required_tasks': num_required_tasks
                },
                'schedule_details': None
            }
        time_window_key = (pred_task_1b, succ_task_1b)
        if time_window_key in data['relative_time_windows']:
            max_delay = float(data['relative_time_windows'][time_window_key])
            if actual_delay > max_delay + 1e-5:
                return {
                    'is_feasible': False,
                    'violation': {
                        'type': 'TIME_WINDOW',
                        'detail': {
                            'pred_task': pred_task_1b,
                            'curr_task': succ_task_1b,
                            'actual_delay': actual_delay,
                            'max_delay': max_delay
                        },
                        'scheduled_count': max(0, num_required_tasks - 1),
                        'num_required_tasks': num_required_tasks
                    },
                    'schedule_details': None
                }

    schedule_details = {
        'task_start_times': task_start_times,
        'task_completion_times': task_completion_times,
        'task_arrival_times': task_arrival_times,
        'uav_paths': uav_paths,
        'uav_missions': uav_paths,
        'uav_departure_times': uav_departure_times,
        'uav_return_info': uav_return_info
    }

    return {
        'is_feasible': True,
        'violation': None,
        'schedule_details': schedule_details
    }
