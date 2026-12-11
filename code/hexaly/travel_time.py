import numpy as np
import os  # [新增] 导入 os 以便处理路径
import sys  # [新增] 导入 sys 以便处理路径

# --- 动态路径配置 ---
# (确保此脚本可以从任何地方正确导入 utils)
try:
    current_script_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_script_path)))
except NameError:
    project_root = os.path.abspath(os.path.join(os.getcwd(), os.pardir))

if project_root not in sys.path:
    # 将 'MY' 目录添加到 sys.path
    sys.path.append(project_root)
# --- 路径配置结束 ---

from utils.load_data import load_ctsp, nums_detec


def calculate_flight_time_matrix(data):
    '''
    计算飞行时间矩阵
    返回三维矩阵: [无人机数量, 位置数量, 位置数量]
    位置0 = 基地 (0,0)
    位置1到N = 目标点
    '''
    # 提取数据
    base_x = data['base_x']
    base_y = data['base_y']
    target_x = data['target_x']
    target_y = data['target_y']
    uav_speeds = data['uav_speeds']

    num_uav = len(uav_speeds)
    num_target = len(target_x)
    num_locations = num_target + 1  # 包括基地

    # 创建位置坐标数组 (基地 + 所有目标)
    locations_x = np.zeros(num_locations)
    locations_y = np.zeros(num_locations)

    # 基地坐标 (位置0)
    locations_x[0] = base_x
    locations_y[0] = base_y

    # 目标坐标 (位置1到num_target)
    locations_x[1:] = target_x
    locations_y[1:] = target_y

    # 计算位置间的欧式距离矩阵 [num_locations, num_locations]
    dist_matrix = np.zeros((num_locations, num_locations))

    for i in range(num_locations):
        for j in range(num_locations):
            dx = locations_x[i] - locations_x[j]
            dy = locations_y[i] - locations_y[j]
            dist_matrix[i, j] = np.sqrt(dx ** 2 + dy ** 2)

    # 创建飞行时间矩阵 [num_uav, num_locations, num_locations]
    flight_time_matrix = np.zeros((num_uav, num_locations, num_locations))

    for u in range(num_uav):
        # 避免除零错误
        if uav_speeds[u] > 0:
            flight_time_matrix[u] = dist_matrix / uav_speeds[u]
        else:
            # 如果速度为0，设为极大值表示不可达
            flight_time_matrix[u] = np.inf

    return flight_time_matrix, locations_x, locations_y


def get_subtask_flight_time_matrix(data):
    """
    计算与MILP模型完全匹配的飞行时间矩阵 f_jj'k。

    返回:
        f_matrix (numpy.ndarray): 三维矩阵 [k, j, j']。
        索引 j 和 j' 的定义:
        0: 虚拟起点 (基地)
        1 to num_task: 真实子任务
        num_task+1: 虚拟终点
    """
    # 提取所需数据
    base_coords = np.array([data['base_x'], data['base_y']])
    target_coords = np.vstack((data['target_x'], data['target_y'])).T
    uav_speeds = data['uav_speeds']
    task_to_target = data['task_to_target']

    num_uav = len(uav_speeds)
    num_task = len(task_to_target)

    # 节点总数 = 基地(0) + 真实子任务(1..h) + 虚拟终点(h+1)
    num_nodes = num_task + 2

    # 1. 构建所有节点的坐标列表
    # 索引 0=基地, 1..h=子任务, h+1=虚拟终点(坐标同基地)
    node_coords = np.zeros((num_nodes, 2))
    node_coords[0] = base_coords
    node_coords[num_task + 1] = base_coords  # 虚拟终点的物理位置是基地

    for j in range(num_task):  # 真实子任务 j 的全局索引是 1..h
        target_idx = task_to_target[j]
        node_coords[j + 1] = target_coords[target_idx]

    # 2. 计算节点间的欧式距离矩阵
    dist_matrix = np.linalg.norm(node_coords[:, np.newaxis, :] - node_coords[np.newaxis, :, :], axis=2)

    # 3. 构建飞行时间矩阵 f[k, j, j']
    flight_time_matrix = np.zeros((num_uav, num_nodes, num_nodes))
    for k in range(num_uav):
        if uav_speeds[k] > 0:
            flight_time_matrix[k, :, :] = dist_matrix / uav_speeds[k]
        else:
            flight_time_matrix[k, :, :] = np.inf  # 速度为0则不可达

    return flight_time_matrix


def validate_flight_time_matrix(flight_time_matrix, uav_speeds):
    """验证飞行时间矩阵的合理性"""
    print("\n[验证飞行时间矩阵]")
    for k in range(len(uav_speeds)):
        print(f"\n无人机{k + 1} (速度: {uav_speeds[k]}):")
        # 检查基地到各目标的飞行时间
        for j in range(1, flight_time_matrix.shape[1]):
            time = flight_time_matrix[k, 0, j]
            print(f"  基地 -> 目标{j}: {time:.2f}s")
        # 检查目标间的飞行时间
        for i in range(1, flight_time_matrix.shape[1]):
            for j in range(1, flight_time_matrix.shape[2]):
                if i != j:
                    time = flight_time_matrix[k, i, j]
                    print(f"  目标{i} -> 目标{j}: {time:.2f}s", end=" | ")
            print()


# --- [已修改] 测试模块 ---
if __name__ == "__main__":

    # --- 1. 加载数据 ---
    # (修正路径，从 MY/utils/ 访问 MY/data/instances/test_data.txt)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)  # (这是 MY 目录)
    data_path = os.path.join(project_root, 'data', 'instances', 'test_data.txt')

    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"错误: 找不到数据文件 '{data_path}'")
        sys.exit(1)

    number_target, number_uav, number_task = nums_detec(lines)
    data = load_ctsp(lines, number_target, number_uav, number_task)

    print(f"--- 分析工作中心 (Target) 平均距离 ---")
    print(f"共 {number_target} 个工作中心 (Targets) 和 1 个基地。")

    # --- 2. 获取所有节点坐标 (Base + Targets) ---
    # (此逻辑借用自 calculate_flight_time_matrix)
    num_locations = number_target + 1
    locations_x = np.zeros(num_locations)
    locations_y = np.zeros(num_locations)
    locations_x[0] = data['base_x']
    locations_y[0] = data['base_y']
    locations_x[1:] = data['target_x']
    locations_y[1:] = data['target_y']

    # --- 3. 计算距离矩阵 (Location x Location) ---
    dist_matrix = np.zeros((num_locations, num_locations))
    for i in range(num_locations):
        for j in range(num_locations):
            dx = locations_x[i] - locations_x[j]
            dy = locations_y[i] - locations_x[j]
            dist_matrix[i, j] = np.sqrt(dx ** 2 + dy ** 2)

    # --- 4. [新] 计算并打印每个工作中心的平均距离 ---
    print("\n[平均距离分析 (欧氏距离)]")

    all_target_dists = []  # 用于计算所有目标到其他节点的平均距离

    for i in range(1, num_locations):  # 循环遍历每个目标 (索引 1 到 N)
        target_id = i

        # 1. 到基地的距离 (节点 0)
        dist_to_base = dist_matrix[target_id, 0]

        # 2. 到其他所有目标的距离
        other_target_dists = []
        for j in range(1, num_locations):  # 再次遍历目标 (1 到 N)
            if i == j:  # 跳过自己
                continue
            other_target_dists.append(dist_matrix[target_id, j])

        # 3. 计算平均值
        if other_target_dists:  # 避免在只有一个目标时除零
            avg_dist_to_others = np.mean(other_target_dists)
        else:
            avg_dist_to_others = 0.0

        # 4. 计算到所有其他节点 (包括基地) 的平均距离
        all_other_nodes_dists = [dist_to_base] + other_target_dists
        overall_avg_dist = np.mean(all_other_nodes_dists)
        all_target_dists.extend(all_other_nodes_dists)

        print(f"\n* 工作中心 {target_id} (坐标: ({locations_x[i]:.0f}, {locations_y[i]:.0f})):")
        print(f"  - 到基地的距离: {dist_to_base:.2f}")
        print(f"  - 到其他 {len(other_target_dists)} 个中心的平均距离: {avg_dist_to_others:.2f}")
        print(f"  - 到所有其他节点 (含基地) 的平均距离: {overall_avg_dist:.2f}")

    if all_target_dists:
        print("\n" + "-" * 30)
        print(f"所有目标到其他节点（含基地）的全局平均距离: {np.mean(all_target_dists):.2f}")

    # --- 5. [保留] 原有的测试代码 ---
    print("\n" + "=" * 30)
    print("原始文件中的测试 (get_subtask_flight_time_matrix):")

    flight_time_matrix = get_subtask_flight_time_matrix(data)
    print(f"飞行时间矩阵形状: {flight_time_matrix.shape}")

    # 示例：查看无人机0从基地(0)到第一个任务(1)的飞行时间
    uav_idx = 0
    from_loc = 0  # 基地
    to_loc = 1  # 第一个任务 (属于目标1)
    time = flight_time_matrix[uav_idx, from_loc, to_loc]
    print(f"无人机{uav_idx}从基地到任务1的飞行时间: {time:.2f} 单位")