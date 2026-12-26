from .fusion import Fusion

from ..states import StateMeasured, State
from ..sensor import SensorOutputDict

AVAILABLE_DECISION_CONFIGS = ["belief_interval", "belief", "plausibility", "fused_mass"]


class DSTFusion(Fusion):
    def __init__(self, environment_states, decision_criterion : str):
        assert decision_criterion in AVAILABLE_DECISION_CONFIGS, \
            f"decision criterion (`{decision_criterion}`) is not among {AVAILABLE_DECISION_CONFIGS}"
        super().__init__(environment_states)

    def run_fusion(self, sensor_outputs : list[SensorOutputDict]):
        return dempster_shafer_fusing_full_outputs(sensor_outputs, self.env_states)


class StateMeasured_with_BeliefInterval(StateMeasured):
    def __init__(self, fused_states : list[State], belief : float, plausibility : float, friendly_name : str = "unnamed"):
        assert belief <= plausibility, "Pl(A) has to be greater or equal Bel(A)"
        self.friendly_name = friendly_name
        self.states = fused_states
        self.belief = belief
        self.plausibility = plausibility

def dempster_combination_rule(                      # m1 ⊕ m2(C) = (Σ A∩B=C m1(A)×m2(B)) / (1 −Σ A∩B=∅ m1(A)×m2(B))
        sensor_1_results : list[StateMeasured],     # Results of sensor 1 - events A
        sensor_2_results : list[StateMeasured]      # Results of sensor 2 - events B
    ) -> list[StateMeasured]:
    # Prepare dictionaries in the simple form for m1 and m2
    m1 = {}
    m2 = {}
    state_name_mapping = {} # keep the mapping to revert the operation
    for res in sensor_1_results:
        current = []
        for state in res.states:
            current.append(state.name)
            if state.name not in state_name_mapping.keys():
                state_name_mapping[state.name] = state
        m1[frozenset(current)] = res.mass
    for res in sensor_2_results:
        current = []
        for state in res.states:
            current.append(state.name)
            if state.name not in state_name_mapping.keys():
                state_name_mapping[state.name] = state
        m2[frozenset(current)] = res.mass
    # initialize variables
    conflict = 0.0
    combined = {}
    # iterate, actual combination
    for A, mass_A in m1.items():
        for B, mass_B in m2.items():
            intersection = A & B
            product = mass_A * mass_B
            if not intersection:
                conflict += product
            else:
                combined[intersection] = (
                    combined.get(intersection, 0.0) + product
                )
    if conflict >= 1.0:
        #TODO: Think of a better way to handle a conflict in Dempster-Shafer
        print("[WARNING] Dempster Combination Rule: Full conflict. Returning all states as possible.")
        all_states = list(state_name_mapping.values())
        return [StateMeasured(
            fused_states=all_states,
            measured_mass=1.0
        )]
    norm = 1.0 - conflict
    for hypothesis in combined:
        combined[hypothesis] /= norm
    # return in StateMeasured format
    states_measured_format = []
    for hypothesis in combined.keys():
        states = [state_name_mapping[x] for x in hypothesis]
        friendly_name = "/".join(hypothesis)
        sm_format = StateMeasured(states, combined[hypothesis], friendly_name)
        states_measured_format.append(sm_format)
    return states_measured_format


def belief_function(                                # Bel(A) = Σ B⊆A m(B) 
        context_states : list[State],               # List of states making up event A
        results : list[StateMeasured]):             # Results - events B
    mass_sum = 0.0
    ctx_list = [x.name for x in context_states]
    for res in results:
        add = False
        for state in res.states:
            if state.name not in ctx_list:
                add = False
                break
            else:
                add = True
        if add:
            mass_sum += res.mass
    return mass_sum


def plausibility_function(                          # Pl(A) = Σ B∩A̸=∅ m(B)
        context_states : list[State],               # List of states making up event A
        results : list[StateMeasured]):             # Results - events B
    mass_sum = 0.0
    for res in results:
        add = False
        for state in res.states:
            for ctx in context_states:
                if state.name == ctx.name:
                    add = True
        if add:
            mass_sum += res.mass
    return mass_sum


def dempster_shafer_fusing_full_outputs(sensor_outputs : list[SensorOutputDict], 
                                environment_states : list[State],
                                decision_config : str = "fused_mass")   -> list[StateMeasured]:
    assert decision_config in ["belief_interval", "belief", "plausibility", "fused_mass"]
    # apply Dempster combination rule to fuse sensors
    combined = sensor_outputs[0].results
    for i in range(len(sensor_outputs)-1):
        combined = dempster_combination_rule(combined, sensor_outputs[i+1].results)
    # decision-making - preparations
    calculate_plausibility = True if decision_config in ["belief_interval", "plausibility"] else False
    calculate_belief = True if decision_config in ["belief_interval", "belief"] else False
    if calculate_plausibility:
        plausibility = {}
        for state in environment_states:
            plausibility[state] = plausibility_function([state], combined)
    if calculate_belief:
        belief = {}
        for state in environment_states:
            belief[state] = belief_function([state], combined)
    # decision-making
    decision_output_list = []
    if decision_config == "belief":
        for state in environment_states:
            decision_output_list.append(StateMeasured([state], belief[state], state.name))
    elif decision_config == "plausibility":
        for state in environment_states:
            decision_output_list.append(StateMeasured([state], plausibility[state], state.name))
    elif decision_config == "fused_mass":
        decision_output_list = combined
    elif decision_config == "belief_interval":
        for state in environment_states:
            decision_output_list.append(StateMeasured_with_BeliefInterval([state], belief[state], plausibility[state], state.name))
    return decision_output_list


def fusion_with_dempster_shafer(sensor_outputs : list[SensorOutputDict], 
                                environment_states : list[State],
                                decision_config : str = "highest_mass",
                                returned_mass_is_a_fusion : bool = False        # if True and if a few events have the same mass, the result
                                                                                # object will have a mass that is a sum of its elements
    ) -> StateMeasured:
    assert decision_config in ["belief_interval_belief_focus", "belief_interval_plausibility_focus",
                                "highest_belief", "highest_plausibility", "highest_mass"]
    # get full outputs in the specific config for DST fusion
    org_config = "belief_interval" if decision_config in ["belief_interval_belief_focus", "belief_interval_plausibility_focus"] else \
                    "belief" if decision_config == "highest_belief" else \
                    "plausibility" if decision_config == "highest_plausibility" else \
                    "fused_mass" if decision_config == "highest_mass" else \
                    None
    assert org_config is not None
    states_list = dempster_shafer_fusing_full_outputs(sensor_outputs, environment_states, org_config)
    # choose the best option according to the chosen method (config)
    if decision_config in ["belief_interval_belief_focus", "belief_interval_plausibility_focus"]:
        focus = decision_config.split("_")[-2]
        undominated = []
        dominated = []
        for opt1 in states_list:
            for opt2 in states_list:
                if opt1.friendly_name == opt2.friendly_name:
                    continue
                if opt1.belief >= opt2.belief and opt1.plausibility >= opt2.plausibility and \
                    (opt1.belief > opt2.belief or opt1.plausibility > opt2.plausibility):
                    dominated.append(opt2)
        for state in states_list:
            if state not in dominated:
                undominated.append(state)
        highest = []
        highest_val = -1.0
        for state in states_list:
            state_val = state.belief if focus == "belief" else state.plausibility
            if len(highest) == 0 or highest_val == state_val:
                highest.append(state)
                highest_val = state_val
            elif highest_val < state_val:
                highest = [state]
                highest_val = state_val
        fused_states = []
        for node in highest:
            fused_states += node.states
        fused_mass = highest_val * len(highest) if returned_mass_is_a_fusion else highest_val
        fused_decisions = StateMeasured(fused_states, fused_mass, "/".join([x.friendly_name for x in highest]))
        return fused_decisions
    if decision_config == "highest_mass":
        highest = []
        for state in states_list:
            if len(highest) == 0 or highest[0].mass == state.mass:
                highest.append(state)
            elif highest[0].mass < state.mass:
                highest = [state]
        # TODO  Think about something more creative in accurate in this scenario than just
        #       returning the first element
        return highest[0]
    if decision_config == "highest_belief" or decision_config == "highest_plausibility":
        highest = []
        for state in states_list:
            if len(highest) == 0 or highest[0].mass == state.mass:
                highest.append(state)
            elif highest[0].mass < state.mass:
                highest = [state]
        fused_states = []
        for node in highest:
            fused_states += node.states
        fused_mass = highest[0].mass * len(highest) if returned_mass_is_a_fusion else highest[0].mass
        fused_decisions = StateMeasured(fused_states, fused_mass, "/".join([x.friendly_name for x in highest]))
        return fused_decisions