# Version3_FinalModel_Corrected.py
# -*- coding: utf-8 -*-
import os
import sys
import time
import tempfile
from pathlib import Path

_MPL_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mplconfig")
os.makedirs(_MPL_CONFIG_DIR, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", _MPL_CONFIG_DIR)

import cplex
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cplex.exceptions import CplexError

# Ensure Python can find utils via project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from utils.load_data import load_ctsp, nums_detec
    from utils.travel_time import get_subtask_flight_time_matrix
except ImportError as e:
    print(f"Error importing utils: {e}")
    sys.exit(1)


class FUAV_OPCT_MILP_Model:
    """
    Use CPLEX to build the MILP model for the FUAV-OPCT problem.
    """

    def __init__(self, data, H=1500, M=None):
        self.data = data
        self.data_filename = None
        self.H = H

        # Extract dimension info
        self.num_uav = len(data['uav_costs'])
        self.num_target = len(data['target_rewards'])
        self.num_task = data['matrix_task_uav_feasible'].shape[0]

        # Sets and parameters
        self.K = range(self.num_uav)
        self.I = range(self.num_target)
        self.J = range(self.num_task)
        self.J_nodes = range(self.num_task + 2)

        self.r_i = data['target_rewards']
        self.time_unit = 1.0
        self.h_k = data['uav_costs'] * self.time_unit
        self.E_k = data['max_flight_times']
        self.p_jk = data['matrix_proce_time']
        self.P_set = data['P_set']
        self.Delta_jj = data['relative_time_windows']
        self.task_belongs_to_target = data['task_to_target']
        self.tasks_in_target = data['target_task_chains']
        self.num_tasks_per_target = [len(chain) for chain in self.tasks_in_target]

        # Config
        self.results_root = os.path.join(script_dir, "exact_results")
        self.results_subdir = ""
        self.save_base_name = None
        self.append_timestamp = True
        self.convergence_dir = None
        self.enable_visualization = True
        self.enable_progress_plot = False
        self.progress_records = []

        # Lexicographic stage-2 fix constraint name:
        # keep the paper MILP as stage-1 objective, and only break time-shift ties in stage-2.
        self.primary_objective_fix_constraint_name = "LexFix_PrimaryObjective"
        self.fixed_t_constraint_prefix = "FixT_z_"
        self.fixed_t_constraint_names = []

        self.is_uav_compatible_with_task = data['matrix_task_uav_feasible']

        # Flight times
        self.f_jjk = get_subtask_flight_time_matrix(data)
        # Now compute Big-M values with actual flight times
        max_start_term = 0.0
        for j in self.J:
            for k in self.K:
                if self.is_uav_compatible_with_task[j, k] == 1:
                    val = float(self.p_jk[j, k]) + float(self.f_jjk[k, 0, j + 1])
                    if val > max_start_term:
                        max_start_term = val
        # C4 start constraints must also fully relax when y_0jk = 0.
        # Since s_k can be as large as H, M must dominate both H and (p + f).
        self.M_time_start = float(self.H) + max_start_term

        max_seq_term = 0.0
        for k in self.K:
            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 0:
                    continue
                for jp in self.J:
                    if j == jp or self.is_uav_compatible_with_task[jp, k] == 0:
                        continue
                    val = float(self.p_jk[jp, k]) + float(self.f_jjk[k, j + 1, jp + 1])
                    if val > max_seq_term:
                        max_seq_term = val
        # Sequence/end constraints use the same pattern and need enough slack
        # to deactivate constraints for non-selected arcs/tasks.
        self.M_time = float(self.H) + max_seq_term

        max_end_term = 0.0
        for k in self.K:
            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 0:
                    continue
                val = float(self.f_jjk[k, j + 1, self.num_task + 1])
                if val > max_end_term:
                    max_end_term = val
        self.M_time_end = float(self.H) + max_end_term

        # Initialize CPLEX
        self.model = cplex.Cplex()
        # Suppress CPLEX console output by default to keep it clean
        self.model.set_log_stream(None)
        self.model.set_error_stream(None)
        self.model.set_warning_stream(None)
        self.model.set_results_stream(None)

    def _define_variables(self):
        try:
            # z_i
            z_names = [f'z_{i + 1}' for i in self.I]
            self.model.variables.add(names=z_names, types=[self.model.variables.type.binary] * len(z_names))
            # u_k
            u_names = [f'u_{k + 1}' for k in self.K]
            self.model.variables.add(names=u_names, types=[self.model.variables.type.binary] * len(u_names))
            # x_jk
            x_names = []
            for j in self.J:
                for k in self.K:
                    if self.is_uav_compatible_with_task[j, k] == 1:
                        x_names.append(f'x_{j + 1}_{k + 1}')
            if x_names:
                self.model.variables.add(names=x_names, types=[self.model.variables.type.binary] * len(x_names))
            # y_jj'k
            y_names = []
            for k in self.K:
                for j_node in self.J_nodes:
                    for jp_node in self.J_nodes:
                        if j_node != jp_node and jp_node != 0 and j_node != self.num_task + 1:
                            # Exclude the artificial direct arc depot_start -> depot_end.
                            if j_node == 0 and jp_node == self.num_task + 1:
                                continue
                            y_names.append(f'y_{j_node}_{jp_node}_{k + 1}')
            if y_names:
                self.model.variables.add(names=y_names, types=[self.model.variables.type.binary] * len(y_names))
            # s_k, e_k
            s_names = [f's_{k + 1}' for k in self.K]
            self.model.variables.add(names=s_names, lb=[0.0] * len(s_names),
                                     types=[self.model.variables.type.continuous] * len(s_names))
            e_names = [f'e_{k + 1}' for k in self.K]
            self.model.variables.add(names=e_names, lb=[0.0] * len(e_names),
                                     types=[self.model.variables.type.continuous] * len(e_names))
            # c_jk
            cjk_names = []
            for j in self.J:
                for k in self.K:
                    if self.is_uav_compatible_with_task[j, k] == 1:
                        cjk_names.append(f'c_{j + 1}_{k + 1}')
            if cjk_names:
                self.model.variables.add(names=cjk_names, lb=[0.0] * len(cjk_names),
                                         types=[self.model.variables.type.continuous] * len(cjk_names))
        except CplexError as e:
            raise e

    def _zero_objective_coefficients(self):
        var_names = self.model.variables.get_names()
        if not var_names:
            return
        self.model.objective.set_linear([(name, 0.0) for name in var_names])

    def _set_primary_objective(self):
        """
        Stage-1 objective (paper MILP, unchanged):
          max sum_i r_i z_i - sum_k h_k (e_k - s_k)
        """
        try:
            self._zero_objective_coefficients()
            self.model.objective.set_sense(self.model.objective.sense.maximize)
            obj_terms = []
            for i in self.I:
                var_name = f'z_{i + 1}'
                coeff = float(self.r_i[i])
                if abs(coeff) > 1e-9:
                    obj_terms.append((var_name, coeff))
            for k in self.K:
                cost_coeff = float(self.h_k[k])
                if abs(cost_coeff) > 1e-9:
                    s_var = f's_{k + 1}'
                    e_var = f'e_{k + 1}'
                    obj_terms.append((s_var, cost_coeff))
                    obj_terms.append((e_var, -cost_coeff))
            if obj_terms:
                self.model.objective.set_linear(obj_terms)
        except CplexError as e:
            raise e

    def _set_secondary_objective_early_departure(self):
        """
        Stage-2 tie-break objective:
          min sum_k s_k
        Only used after fixing stage-1 primary objective value.
        """
        try:
            self._zero_objective_coefficients()
            self.model.objective.set_sense(self.model.objective.sense.minimize)
            obj_terms = [(f's_{k + 1}', 1.0) for k in self.K]
            if obj_terms:
                self.model.objective.set_linear(obj_terms)
        except CplexError as e:
            raise e

    def _define_objective(self):
        # Backward-compatible wrapper.
        self._set_primary_objective()

    def _add_primary_objective_fix_constraint(self, primary_value, tol=1e-6):
        """
        Keep stage-1 objective value fixed (within tolerance) before stage-2 tie-break:
          sum_i r_i z_i - sum_k h_k (e_k - s_k) >= primary_value - tol
        """
        const_name = self.primary_objective_fix_constraint_name
        self._remove_primary_objective_fix_constraint()

        lhs_vars = []
        lhs_coeffs = []
        for i in self.I:
            coeff = float(self.r_i[i])
            if abs(coeff) > 1e-9:
                lhs_vars.append(f'z_{i + 1}')
                lhs_coeffs.append(coeff)
        for k in self.K:
            coeff = float(self.h_k[k])
            if abs(coeff) > 1e-9:
                lhs_vars.append(f's_{k + 1}')
                lhs_coeffs.append(coeff)
                lhs_vars.append(f'e_{k + 1}')
                lhs_coeffs.append(-coeff)

        rhs = float(primary_value) - float(tol)
        self.model.linear_constraints.add(
            lin_expr=[cplex.SparsePair(ind=lhs_vars, val=lhs_coeffs)],
            senses=["G"],
            rhs=[rhs],
            names=[const_name],
        )

    def _remove_primary_objective_fix_constraint(self):
        try:
            idx = self.model.linear_constraints.get_indices(self.primary_objective_fix_constraint_name)
            self.model.linear_constraints.delete(idx)
        except CplexError:
            pass

    def _add_fixed_T_constraints(self, T):
        """
        Fix task-selection variables z_i to a given binary vector T.
        """
        self._remove_fixed_T_constraints()
        if T is None:
            raise ValueError("T cannot be None.")
        if len(T) != self.num_target:
            raise ValueError(f"Fixed-T length mismatch: expected {self.num_target}, got {len(T)}.")

        names = []
        lin_expr = []
        senses = []
        rhs = []
        for i in self.I:
            t_val = int(T[i])
            if t_val not in (0, 1):
                raise ValueError(f"T[{i}] must be 0/1, got {T[i]}.")
            names.append(f"{self.fixed_t_constraint_prefix}{i + 1}")
            lin_expr.append(cplex.SparsePair(ind=[f'z_{i + 1}'], val=[1.0]))
            senses.append("E")
            rhs.append(float(t_val))

        if names:
            self.model.linear_constraints.add(
                lin_expr=lin_expr,
                senses=senses,
                rhs=rhs,
                names=names,
            )
            self.fixed_t_constraint_names = list(names)

    def _remove_fixed_T_constraints(self):
        """
        Remove all previously added fixed-T constraints.
        """
        if not self.fixed_t_constraint_names:
            return
        indices = []
        for name in self.fixed_t_constraint_names:
            try:
                indices.append(self.model.linear_constraints.get_indices(name))
            except CplexError:
                pass
        if indices:
            self.model.linear_constraints.delete(indices)
        self.fixed_t_constraint_names = []

    def _add_constraints(self):
        try:
            self._add_C1_target_completion()
            self._add_C2_assignment_activation()
            self._add_C3_routing_flow()
            self._add_C4_intra_uav_temporal()
            self._add_C5_inter_task_dependencies()
            self._add_C6_resource_horizon()
            self._add_helper_time_constraints()
        except CplexError as e:
            raise e
        except KeyError as e:
            raise e
        except IndexError as e:
            raise e

    def _add_C1_target_completion(self):
        # Redundant strengthening constraint:
        # C2_AssignUnique already enforces the same feasible set relation with z_i.
        for i in self.I:
            num_tasks_in_i = self.num_tasks_per_target[i]
            if num_tasks_in_i == 0: continue
            lhs_vars = []
            lhs_coeffs = []
            for j in self.J:
                if self.task_belongs_to_target[j] == i:
                    for k in self.K:
                        if self.is_uav_compatible_with_task[j, k] == 1:
                            lhs_vars.append(f'x_{j + 1}_{k + 1}')
                            lhs_coeffs.append(1.0)
            if not lhs_vars and num_tasks_in_i > 0:
                continue
            lhs_vars.append(f'z_{i + 1}')
            lhs_coeffs.append(-float(num_tasks_in_i))
            const_name = f'C1_TargetComplete_{i + 1}'
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars, val=lhs_coeffs)], senses=["E"],
                                              rhs=[0.0], names=[const_name])

    def _add_C2_assignment_activation(self):
        for j in self.J:
            lhs_vars = []
            lhs_coeffs = []
            for k in self.K:
                if self.is_uav_compatible_with_task[j, k] == 1:
                    lhs_vars.append(f'x_{j + 1}_{k + 1}')
                    lhs_coeffs.append(1.0)
            if not lhs_vars: continue
            target_i = self.task_belongs_to_target[j]
            lhs_vars.append(f'z_{target_i + 1}')
            lhs_coeffs.append(-1.0)
            const_name = f'C2_AssignUnique_{j + 1}'
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars, val=lhs_coeffs)], senses=["E"],
                                              rhs=[0.0], names=[const_name])

        for j in self.J:
            for k in self.K:
                if self.is_uav_compatible_with_task[j, k] == 1:
                    var_x = f'x_{j + 1}_{k + 1}'
                    var_u = f'u_{k + 1}'
                    const_name = f'C2_AssignImpliesActive_{j + 1}_{k + 1}'
                    self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=[var_x, var_u], val=[1.0, -1.0])],
                                                      senses=["L"], rhs=[0.0], names=[const_name])

        for k in self.K:
            lhs_vars = []
            lhs_coeffs = []
            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 1:
                    lhs_vars.append(f'x_{j + 1}_{k + 1}')
                    lhs_coeffs.append(1.0)
            if not lhs_vars: continue
            lhs_vars.append(f'u_{k + 1}')
            lhs_coeffs.append(-1.0)
            const_name = f'C2_ActiveImpliesAssign_{k + 1}'
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars, val=lhs_coeffs)], senses=["G"],
                                              rhs=[0.0], names=[const_name])

    def _add_C3_routing_flow(self):
        depot_start_node = 0
        depot_end_node = self.num_task + 1
        for k in self.K:
            for j in self.J:
                task_node_j = j + 1
                lhs_vars_6 = []
                for jp_node in self.J_nodes:
                    if task_node_j != jp_node and (1 <= jp_node <= self.num_task or jp_node == depot_end_node):
                        lhs_vars_6.append(f'y_{task_node_j}_{jp_node}_{k + 1}')
                lhs_coeffs_6 = [1.0] * len(lhs_vars_6)
                lhs_vars_7 = []
                for jp_node in self.J_nodes:
                    if task_node_j != jp_node and (jp_node == depot_start_node or (1 <= jp_node <= self.num_task)):
                        lhs_vars_7.append(f'y_{jp_node}_{task_node_j}_{k + 1}')
                lhs_coeffs_7 = [1.0] * len(lhs_vars_7)
                if self.is_uav_compatible_with_task[j, k] == 1:
                    var_xjk = f'x_{j + 1}_{k + 1}'
                    lhs_vars_6.append(var_xjk)
                    lhs_coeffs_6.append(-1.0)
                    self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_6, val=lhs_coeffs_6)],
                                                      senses=["E"], rhs=[0.0],
                                                      names=[f'C3_FlowOut_{task_node_j}_{k + 1}'])
                    lhs_vars_7.append(var_xjk)
                    lhs_coeffs_7.append(-1.0)
                    self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_7, val=lhs_coeffs_7)],
                                                      senses=["E"], rhs=[0.0],
                                                      names=[f'C3_FlowIn_{task_node_j}_{k + 1}'])
                else:
                    if lhs_vars_6:
                        self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_6, val=lhs_coeffs_6)],
                                                          senses=["E"], rhs=[0.0],
                                                          names=[f'C3_FlowOut_{task_node_j}_{k + 1}'])
                    if lhs_vars_7:
                        self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_7, val=lhs_coeffs_7)],
                                                          senses=["E"], rhs=[0.0],
                                                          names=[f'C3_FlowIn_{task_node_j}_{k + 1}'])

            lhs_vars_start = [f'y_{depot_start_node}_{j + 1}_{k + 1}' for j in self.J]
            lhs_vars_start.append(f'u_{k + 1}')
            lhs_coeffs_start = [1.0] * len(self.J) + [-1.0]
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_start, val=lhs_coeffs_start)],
                                              senses=["E"], rhs=[0.0], names=[f'C3_FlowStart_{k + 1}'])

            lhs_vars_end = [f'y_{j + 1}_{depot_end_node}_{k + 1}' for j in self.J]
            lhs_vars_end.append(f'u_{k + 1}')
            lhs_coeffs_end = [1.0] * len(self.J) + [-1.0]
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_end, val=lhs_coeffs_end)],
                                              senses=["E"], rhs=[0.0], names=[f'C3_FlowEnd_{k + 1}'])

    def _add_C4_intra_uav_temporal(self):
        depot_start_node = 0
        depot_end_node = self.num_task + 1
        for k in self.K:
            var_sk = f's_{k + 1}'
            var_ek = f'e_{k + 1}'
            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 0: continue
                task_node_j = j + 1
                var_cjk = f'c_{j + 1}_{k + 1}'
                var_xjk = f'x_{j + 1}_{k + 1}'
                self.model.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[var_cjk, var_xjk], val=[1.0, -self.M_time])], senses=["L"],
                    rhs=[0.0], names=[f'C4_TimeActive_{j + 1}_{k + 1}'])

                var_y0jk = f'y_{depot_start_node}_{task_node_j}_{k + 1}'
                p_jk_val = self.p_jk[j, k]
                f_0jk_val = self.f_jjk[k, depot_start_node, task_node_j]
                lhs_vars_11 = [var_cjk, var_sk, var_y0jk]
                lhs_coeffs_11 = [1.0, -1.0, -self.M_time_start]
                rhs_11 = p_jk_val + f_0jk_val - self.M_time_start
                self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_11, val=lhs_coeffs_11)],
                                                  senses=["G"], rhs=[rhs_11], names=[f'C4_TimeStart_{j + 1}_{k + 1}'])

                for jp in self.J:
                    if j == jp: continue
                    if self.is_uav_compatible_with_task[jp, k] == 0: continue
                    task_node_jp = jp + 1
                    var_cjpk = f'c_{jp + 1}_{k + 1}'
                    var_yjjk = f'y_{task_node_j}_{task_node_jp}_{k + 1}'
                    var_xjpk = f'x_{jp + 1}_{k + 1}'
                    p_jpk_val = self.p_jk[jp, k]
                    f_jjk_val = self.f_jjk[k, task_node_j, task_node_jp]
                    lhs_vars_12 = [var_cjpk, var_cjk, var_yjjk, var_xjk, var_xjpk]
                    lhs_coeffs_12 = [1.0, -1.0, -self.M_time, -self.M_time, -self.M_time]
                    rhs_12 = p_jpk_val + f_jjk_val - 3.0 * self.M_time
                    self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_12, val=lhs_coeffs_12)],
                                                      senses=["G"], rhs=[rhs_12],
                                                      names=[f'C4_TimeSeq_{j + 1}_{jp + 1}_{k + 1}'])

                var_yjHk = f'y_{task_node_j}_{depot_end_node}_{k + 1}'
                f_jHk_val = self.f_jjk[k, task_node_j, depot_end_node]
                lhs_vars_13 = [var_ek, var_cjk, var_yjHk]
                lhs_coeffs_13 = [1.0, -1.0, -self.M_time_end]
                rhs_13 = f_jHk_val - self.M_time_end
                self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_13, val=lhs_coeffs_13)],
                                                  senses=["G"], rhs=[rhs_13], names=[f'C4_TimeEnd_{j + 1}_{k + 1}'])

    def _add_C5_inter_task_dependencies(self):
        for j_task, jp_task in self.P_set:
            j = j_task - 1
            jp = jp_task - 1
            delta_jj = self.Delta_jj.get((j_task, jp_task), None)
            for k in self.K:
                if self.is_uav_compatible_with_task[j, k] == 0: continue
                var_cjk = f'c_{j + 1}_{k + 1}'
                var_xjk = f'x_{j + 1}_{k + 1}'
                for kp in self.K:
                    if self.is_uav_compatible_with_task[jp, kp] == 0: continue
                    var_cjpkp = f'c_{jp + 1}_{kp + 1}'
                    var_xjpkp = f'x_{jp + 1}_{kp + 1}'
                    p_jpkp_val = self.p_jk[jp, kp]

                    lhs_vars_14 = [var_cjpkp, var_cjk, var_xjk, var_xjpkp]
                    lhs_coeffs_14 = [1.0, -1.0, -self.M_time, -self.M_time]
                    rhs_14 = p_jpkp_val - 2.0 * self.M_time
                    self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_14, val=lhs_coeffs_14)],
                                                      senses=["G"], rhs=[rhs_14],
                                                      names=[f'C5_Precedence_{j + 1}_{jp + 1}_{k + 1}_{kp + 1}'])

                    if delta_jj is not None:
                        lhs_vars_15 = [var_cjpkp, var_cjk, var_xjk, var_xjpkp]
                        lhs_coeffs_15 = [1.0, -1.0, self.M_time, self.M_time]
                        rhs_15 = delta_jj + p_jpkp_val + 2.0 * self.M_time
                        self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_15, val=lhs_coeffs_15)],
                                                          senses=["L"], rhs=[rhs_15],
                                                          names=[f'C5_TimeWindow_{j + 1}_{jp + 1}_{k + 1}_{kp + 1}'])

    def _add_C6_resource_horizon(self):
        for k in self.K:
            lhs_vars_16 = []
            lhs_coeffs_16 = []
            for j_node in self.J_nodes:
                for jp_node in self.J_nodes:
                    if j_node != jp_node and jp_node != 0 and j_node != self.num_task + 1:
                        if j_node == 0 and jp_node == self.num_task + 1:
                            continue
                        var_y = f'y_{j_node}_{jp_node}_{k + 1}'
                        flight_time = self.f_jjk[k, j_node, jp_node]
                        if flight_time > 1e-6:
                            lhs_vars_16.append(var_y)
                            lhs_coeffs_16.append(flight_time)
            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 1:
                    var_x = f'x_{j + 1}_{k + 1}'
                    proc_time = self.p_jk[j, k]
                    if proc_time > 1e-6:
                        lhs_vars_16.append(var_x)
                        lhs_coeffs_16.append(proc_time)
            lhs_vars_16.append(f'u_{k + 1}')
            lhs_coeffs_16.append(-float(self.E_k[k]))
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=lhs_vars_16, val=lhs_coeffs_16)],
                                              senses=["L"], rhs=[0.0], names=[f'C6_Endurance_{k + 1}'])

            var_ek = f'e_{k + 1}'
            var_uk = f'u_{k + 1}'
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=[var_ek, var_uk], val=[1.0, -self.H])],
                                              senses=["L"], rhs=[0.0], names=[f'C6_Horizon_{k + 1}'])

    def _add_helper_time_constraints(self):
        for k in self.K:
            var_ek = f'e_{k + 1}'
            var_sk = f's_{k + 1}'
            var_uk = f'u_{k + 1}'
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=[var_ek, var_sk], val=[1.0, -1.0])],
                                              senses=["G"], rhs=[0.0], names=[f'Helper_EndTimeStart_{k + 1}'])
            self.model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=[var_sk, var_uk], val=[1.0, -self.H])],
                                              senses=["L"], rhs=[0.0], names=[f'Helper_StartBound_{k + 1}'])

            for j in self.J:
                if self.is_uav_compatible_with_task[j, k] == 0: continue
                var_cjk = f'c_{j + 1}_{k + 1}'
                var_xjk = f'x_{j + 1}_{k + 1}'
                self.model.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[var_cjk, var_xjk], val=[1.0, -self.H])], senses=["L"], rhs=[0.0],
                    names=[f'Helper_CBound_{j + 1}_{k + 1}'])
                self.model.linear_constraints.add(
                    lin_expr=[cplex.SparsePair(ind=[var_ek, var_cjk, var_xjk], val=[1.0, -1.0, -self.H])], senses=["G"],
                    rhs=[-self.H], names=[f'Helper_EndAfterTask_{j + 1}_{k + 1}'])

    def build_model(self):
        # build silently
        self._define_variables()
        self._define_objective()
        self._add_constraints()
        return self.model

    def _collect_solution_snapshot(self):
        status_string = self.model.solution.get_status_string()
        status_code = self.model.solution.get_status()
        try:
            gap_val = self.model.solution.MIP.get_mip_relative_gap()
        except Exception:
            gap_val = None

        var_names = self.model.variables.get_names()
        values = self.model.solution.get_values()
        value_map = dict(zip(var_names, values))
        objective_value = self.model.solution.get_objective_value()

        primary_objective = 0.0
        for i in self.I:
            primary_objective += float(self.r_i[i]) * float(value_map.get(f'z_{i + 1}', 0.0))
        for k in self.K:
            coeff = float(self.h_k[k])
            primary_objective += coeff * float(value_map.get(f's_{k + 1}', 0.0))
            primary_objective -= coeff * float(value_map.get(f'e_{k + 1}', 0.0))

        secondary_objective = 0.0
        for k in self.K:
            secondary_objective += float(value_map.get(f's_{k + 1}', 0.0))

        nonzero_values = {}
        for name, val in value_map.items():
            if abs(val) > 1e-6:
                nonzero_values[name] = val

        return {
            "status_string": status_string,
            "status_code": status_code,
            "gap": gap_val,
            "objective_value": objective_value,
            "primary_objective": primary_objective,
            "secondary_objective": secondary_objective,
            "nonzero_values": nonzero_values,
        }

    def _is_stage_optimal(self, snapshot, exact_gap_tol=1e-9):
        if snapshot is None:
            return False
        gap_val = snapshot.get("gap", None)
        if gap_val is None or float(gap_val) > float(exact_gap_tol):
            return False
        status_code = int(snapshot.get("status_code", -1))
        if status_code in (1, 101, 102):
            return True
        status_str = str(snapshot.get("status_string", "")).lower()
        return "optimal" in status_str

    def _is_primary_stage_optimal(self, snapshot, exact_gap_tol=1e-9):
        # Backward-compatible alias for stage optimality check.
        return self._is_stage_optimal(snapshot, exact_gap_tol=exact_gap_tol)

    def solve_and_display(self, time_limit=300, quiet=True, exact=True, mipgap=0.0, lex_fix_tol=1e-6, exact_gap_tol=1e-9):
        self.model.parameters.timelimit.set(time_limit)
        try:
            temp_root = tempfile.gettempdir()
            nodefile_dir = os.path.join(temp_root, "cplex_nodefile")
            os.makedirs(nodefile_dir, exist_ok=True)
            self.model.parameters.mip.strategy.file.set(3)
            self.model.parameters.mip.tolerances.mipgap.set(float(mipgap))
            self.model.parameters.workdir.set(nodefile_dir)
            self.model.parameters.emphasis.memory.set(1)
        except Exception:
            pass

        # Clean any previous lexicographic primary-fix cut before a new stage-1 solve.
        self._remove_primary_objective_fix_constraint()

        progress_records = []
        progress_start = time.perf_counter()
        if getattr(self, "enable_progress_plot", False):
            try:
                class ProgressCallback(cplex.callbacks.MIPInfoCallback):
                    def __call__(self_inner):
                        try:
                            t = time.perf_counter() - progress_start
                            gap = self_inner.get_MIP_relative_gap()
                            best = self_inner.get_best_objective_value()
                            inc = self_inner.get_incumbent_objective_value()
                            progress_records.append((t, best, inc, gap))
                        except Exception:
                            pass

                self.model.register_callback(ProgressCallback)
            except Exception:
                pass

        if not quiet:
            print(f"\n--- Starting Solver (Time Limit: {time_limit}s, MIPGap: {float(mipgap):.6g}, Exact: {exact}) ---")

        start_time = time.perf_counter()

        results_root = getattr(self, "results_root", os.path.join(script_dir, "exact_results"))
        results_subdir = getattr(self, "results_subdir", "")
        results_dir = os.path.join(results_root, results_subdir) if results_subdir else results_root
        os.makedirs(results_dir, exist_ok=True)
        base_name = self.save_base_name or (Path(self.data_filename).stem if self.data_filename else "solution")
        save_filename = f"{base_name}.txt"
        save_path = os.path.join(results_dir, save_filename)

        primary_snapshot = None
        final_snapshot = None
        lex_tie_break_applied = False
        lex_tie_break_status = "No"
        secondary_objective_value = None

        try:
            # Stage-1: paper MILP primary objective.
            self._set_primary_objective()
            self.model.solve()
            primary_snapshot = self._collect_solution_snapshot()
            final_snapshot = primary_snapshot

            # Stage-2 tie-break (min sum s_k), only in exact mode after proven stage-1 optimality.
            if exact and self._is_primary_stage_optimal(primary_snapshot, exact_gap_tol=exact_gap_tol):
                self._add_primary_objective_fix_constraint(primary_snapshot["primary_objective"], tol=lex_fix_tol)
                self._set_secondary_objective_early_departure()
                try:
                    self.model.solve()
                    secondary_snapshot = self._collect_solution_snapshot()
                    final_snapshot = secondary_snapshot
                    lex_tie_break_applied = True
                    secondary_objective_value = secondary_snapshot["secondary_objective"]
                    stage2_optimal = self._is_stage_optimal(secondary_snapshot, exact_gap_tol=exact_gap_tol)
                    if stage2_optimal:
                        lex_tie_break_status = "Yes (optimal)"
                    else:
                        lex_tie_break_status = "Partial / heuristic tie-break only"
                except CplexError:
                    final_snapshot = primary_snapshot
                    lex_tie_break_applied = False
                    lex_tie_break_status = "No"
            elif exact and (not quiet):
                print("Primary stage not proven optimal; lexicographic stage-2 tie-break is skipped.")

            end_time = time.perf_counter()
            solve_time = end_time - start_time

            if getattr(self, "enable_progress_plot", False) and progress_records:
                conv_dir = self.convergence_dir or results_dir
                os.makedirs(conv_dir, exist_ok=True)
                self.save_convergence_plot(progress_records, conv_dir, base_name)

            primary_stage_objective_value = primary_snapshot["primary_objective"]
            final_primary_objective_value = final_snapshot["primary_objective"]
            if lex_tie_break_applied:
                secondary_objective_value = final_snapshot["secondary_objective"]

            meta = {
                "Data File": self.data_filename,
                "H": getattr(self, "H", None),
                "Time Limit (s)": time_limit,
                "MIPGap": final_snapshot["gap"],
                "Primary Stage MIPGap": (primary_snapshot["gap"] if primary_snapshot is not None else None),
                "Primary Objective Value": primary_stage_objective_value,
                "Primary Objective Value (Final Solution)": final_primary_objective_value,
                "Secondary Objective Value (sum s_k)": secondary_objective_value if lex_tie_break_applied else None,
                "Lexicographic Tie-Break Applied": lex_tie_break_status,
            }

            self.save_solution_to_file(
                save_path,
                final_snapshot["status_string"],
                final_primary_objective_value,
                solve_time,
                final_snapshot["nonzero_values"],
                meta=meta,
            )

            if not quiet:
                print(f"Current data file: {self.data_filename}")
                print(f"Solution status: {final_snapshot['status_string']}")
                if final_snapshot["gap"] is None:
                    print("MIP gap: unknown")
                else:
                    print(f"MIP gap: {float(final_snapshot['gap']):.2%}")
                print(f"Primary Objective Value (Stage 1): {primary_stage_objective_value:.4f}")
                print(f"Primary Objective Value (Final): {final_primary_objective_value:.4f}")
                if lex_tie_break_applied and secondary_objective_value is not None:
                    print(f"Secondary Objective Value (sum s_k): {secondary_objective_value:.4f}")
                print(f"Lexicographic Tie-Break Applied: {lex_tie_break_status}")
                sel_targets = sorted(
                    int(name.split('_')[1])
                    for name, val in final_snapshot["nonzero_values"].items()
                    if name.startswith('z_') and val > 0.5
                )
                print(f"Selected targets: {sel_targets}")
                print(f"Solve time: {solve_time:.2f}s")

        except CplexError:
            end_time = time.perf_counter()
            solve_time = end_time - start_time
            if not quiet:
                print(f"Current data file: {self.data_filename}")
                print("No feasible solution found.")
                print(f"Solve time: {solve_time:.2f}s")
                try:
                    conflict_dir = tempfile.mkdtemp(prefix="cplex_conflict_")
                    conflict_path = os.path.join(conflict_dir, f"{base_name}_conflict.clp")
                    self.model.conflict.refine(self.model.conflict.all_constraints())
                    self.model.conflict.write(conflict_path)
                    print(f"Conflict written to: {conflict_path}")
                except Exception as ce:
                    print(f"Conflict refiner failed: {ce}")
                try:
                    lp_dir = tempfile.mkdtemp(prefix="cplex_lp_")
                    lp_path = os.path.join(lp_dir, f"{base_name}_debug.lp")
                    self.model.write(lp_path)
                    print(f"Model LP written to: {lp_path}")
                except Exception as le:
                    print(f"LP dump failed: {le}")

        except Exception as e:
            end_time = time.perf_counter()
            solve_time = end_time - start_time
            if not quiet:
                print(f"Solver error: {e}")

    def solve_fixed_T_lexicographic(
        self,
        T,
        time_limit_stage1=300,
        time_limit_stage2=300,
        quiet=True,
        exact=True,
        mipgap=0.0,
        lex_fix_tol=1e-6,
        exact_gap_tol=1e-9,
        mipgap_stage1=0.0,
        mipgap_stage2=0.0,
        stage1_exact_required_for_stage2=True,
    ):
        """
        Solve the lexicographic MILP with task-selection vector T fixed on z_i.
        Stage-1: paper primary objective.
        Stage-2: tie-break min sum s_k, only when stage-1 is accepted as optimal by current exact policy.
        """
        result = {
            "status": "error",
            "status_code": None,
            "status_string": None,
            "primary_objective": None,
            "secondary_objective": None,
            "nonzero_values": {},
            "stage2_applied": False,
            "stage1_status": None,
            "stage2_status": None,
        }

        # Backward compatibility:
        # - legacy `mipgap` still acts as a shared stage gap when stage-specific gaps are left at defaults.
        # - explicit stage-specific gaps take precedence.
        stage1_gap = float(mipgap_stage1)
        stage2_gap = float(mipgap_stage2)
        legacy_shared_gap = float(mipgap)
        if legacy_shared_gap > 0.0 and stage1_gap == 0.0 and stage2_gap == 0.0:
            stage1_gap = legacy_shared_gap
            stage2_gap = legacy_shared_gap

        try:
            temp_root = tempfile.gettempdir()
            nodefile_dir = os.path.join(temp_root, "cplex_nodefile")
            os.makedirs(nodefile_dir, exist_ok=True)
            self.model.parameters.mip.strategy.file.set(3)
            self.model.parameters.mip.tolerances.mipgap.set(stage1_gap)
            self.model.parameters.workdir.set(nodefile_dir)
            self.model.parameters.emphasis.memory.set(1)
        except Exception:
            pass

        primary_snapshot = None
        stage2_snapshot = None
        final_snapshot = None
        stage2_applied = False

        try:
            # Ensure clean state before a new fixed-T run.
            self._remove_primary_objective_fix_constraint()
            self._add_fixed_T_constraints(T)

            # Stage-1: primary objective under fixed T.
            self.model.parameters.timelimit.set(float(time_limit_stage1))
            self.model.parameters.mip.tolerances.mipgap.set(stage1_gap)
            self._set_primary_objective()
            self.model.solve()
            primary_snapshot = self._collect_solution_snapshot()
            final_snapshot = primary_snapshot

            # Stage-2: preserve stage-1 optimum then minimize sum s_k.
            stage1_exact_enough = self._is_primary_stage_optimal(
                primary_snapshot,
                exact_gap_tol=exact_gap_tol,
            )
            should_run_stage2 = bool(exact) and (
                (not bool(stage1_exact_required_for_stage2)) or stage1_exact_enough
            )
            if should_run_stage2:
                self._add_primary_objective_fix_constraint(primary_snapshot["primary_objective"], tol=lex_fix_tol)
                self.model.parameters.timelimit.set(float(time_limit_stage2))
                self.model.parameters.mip.tolerances.mipgap.set(stage2_gap)
                self._set_secondary_objective_early_departure()
                self.model.solve()
                stage2_snapshot = self._collect_solution_snapshot()
                final_snapshot = stage2_snapshot
                stage2_applied = True
            elif exact and bool(stage1_exact_required_for_stage2) and (not quiet):
                print("Fixed-T stage-1 not proven optimal; stage-2 tie-break is skipped.")

            if final_snapshot is not None:
                secondary_obj_value = (
                    stage2_snapshot["secondary_objective"]
                    if stage2_applied and stage2_snapshot is not None
                    else None
                )
                result.update({
                    "status": "ok",
                    "status_code": final_snapshot["status_code"],
                    "status_string": final_snapshot["status_string"],
                    "primary_objective": final_snapshot["primary_objective"],
                    "secondary_objective": secondary_obj_value,
                    "nonzero_values": final_snapshot["nonzero_values"],
                    "stage2_applied": stage2_applied,
                    "stage1_status": (primary_snapshot["status_string"] if primary_snapshot is not None else None),
                    "stage2_status": (stage2_snapshot["status_string"] if stage2_snapshot is not None else None),
                })
            return result

        except CplexError as e:
            result.update({
                "status": "cplex_error",
                "status_string": str(e),
                "stage1_status": (primary_snapshot["status_string"] if primary_snapshot is not None else None),
                "stage2_status": (stage2_snapshot["status_string"] if stage2_snapshot is not None else None),
            })
            return result

        finally:
            # Always clear temporary fixed-T and lex-fix constraints for repeated calls.
            self._remove_fixed_T_constraints()
            self._remove_primary_objective_fix_constraint()
            self._set_primary_objective()

    def save_convergence_plot(self, progress_records, results_dir, base_name):
        try:
            times = [r[0] for r in progress_records if r[0] is not None]
            bests = [r[1] for r in progress_records if r[0] is not None and r[1] is not None]
            incs = [r[2] for r in progress_records if r[0] is not None and r[2] is not None]

            if not times: return

            fig, ax1 = plt.subplots(figsize=(8, 5))
            if incs:
                ax1.plot(times[:len(incs)], incs, label="Incumbent", color="tab:blue")
            if bests:
                ax1.plot(times[:len(bests)], bests, label="Best Bound", color="tab:orange")
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("Objective")
            ax1.grid(True, linestyle="--", alpha=0.4)
            ax1.legend(loc="best")

            conv_path = os.path.join(results_dir, f"{base_name}_convergence.png")
            plt.tight_layout()
            plt.savefig(conv_path, dpi=150)
            plt.close(fig)
        except:
            pass

    def save_solution_to_file(self, filename, status, objective, solve_time, val_dict, meta=None):
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(f"Solve Time (s): {solve_time:.4f}\n")
                f.write(f"Solution Status: {status}\n")
                f.write(f"Objective Value: {objective:.4f}\n")
                if meta:
                    for k, v in meta.items():
                        if v is None:
                            continue
                        f.write(f"{k}: {v}\n")
                f.write("\n")
                f.write("--- Variable Values ---\n")
                all_keys = sorted(val_dict.keys())
                for k in all_keys:
                    val = val_dict[k]
                    if k.startswith(('x', 'y', 'z', 'u')):
                        f.write(f"{k}: {int(round(val))}\n")
                    else:
                        f.write(f"{k}: {val:.4f}\n")
        except:
            pass


if __name__ == '__main__':
    """
    Ad-hoc debug runner for a specific instance.
    Currently targets Relax/FUAV_mfjs04.txt with H=1000 to reproduce infeasibility/none-obj.
    """
    env_dir = os.path.join(project_root, 'data')
    data_filename = os.path.join('Fattahi-FUAV-dataset', 'Relax', 'FUAV_mfjs09.txt')
    data_path = os.path.join(env_dir, data_filename)

    # Print solve logs directly to console; no files are written.
    debug_quiet = False

    if os.path.exists(data_path):
        if not debug_quiet:
            print(f"Debug run on: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        num_target, num_uav, num_task = nums_detec(lines, new_format=True)
        data = load_ctsp(lines, num_target, num_uav, num_task, new_format=True)

        model = FUAV_OPCT_MILP_Model(data, H=1000)
        model.data_filename = data_path  # full path for clarity in logs
        model.enable_visualization = True
        model.enable_progress_plot = True
        model.build_model()
        model.solve_and_display(time_limit=180, quiet=debug_quiet)
    else:
        if not debug_quiet:
            print(f"File not found: {data_path}")

