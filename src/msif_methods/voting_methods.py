from ..states import StateMeasured, State
from ..sensor import SensorOutputDict

from copy import deepcopy

def fusion_simple_voting(sensor_outputs : list[SensorOutputDict],
                         environment_states : list[State]) -> StateMeasured:
    # prepare the counter
    count_results = dict()
    for state in environment_states:
        count_results[state.name] = 0
    for s in sensor_outputs:
    # find the sensor's choice
        if len(s.results) == 0: 
            print(f"Sensor {s.sensor.name} gave no results")
            continue
        sensor_choice = None
        for r in s.results:
            if sensor_choice == None or r.mass > sensor_choice.mass:
                sensor_choice = r
    # add the choice to the counter
        for state in sensor_choice.states:
            count_results[state.name] = count_results[state.name] + 1
    # as a final decision choose the state with highest score
    final_decision = []
    for state in count_results.keys():
        if len(final_decision) == 0 or count_results[final_decision[0]] == count_results[state]:
            final_decision.append(state)
        elif count_results[final_decision[0]] < count_results[state]:
            final_decision = [state]
    # prepare final StateMeasured to return
    mass = count_results[final_decision[0]] / len(sensor_outputs)
    name = ""
    temp = []
    for state_name in final_decision:
        for state in environment_states:
            if state_name == state.name:
                temp.append(state)
    for s in final_decision:
        name = name + s + "/"
    name = name.rstrip("/")
    final_decision = StateMeasured(temp, mass, name)
    return final_decision


def fusion_cumulative_voting(sensor_outputs : list[SensorOutputDict],
                         environment_states : list[State]) -> StateMeasured:
    # prepare the counter
    count_results = dict()
    for state in environment_states:
        count_results[state.name] = 0
    # add sensor's choices to the counter
    # cumulative vote sum = 1
    for s in sensor_outputs:
        if len(s.results) == 0: 
            print(f"Sensor {s.sensor.name} gave no results")
            continue
        for r in s.results:
            for state in r.states:
                count_results[state.name] += r.mass
    # as a final decision choose the state with highest score
    final_decision = []
    for state in count_results.keys():
        if len(final_decision) == 0 or count_results[final_decision[0]] == count_results[state]:
            final_decision.append(state)
        elif count_results[final_decision[0]] < count_results[state]:
            final_decision = [state]
    # prepare final StateMeasured to return
    mass = count_results[final_decision[0]] / len(sensor_outputs)
    name = ""
    temp = []
    for state_name in final_decision:
        for state in environment_states:
            if state_name == state.name:
                temp.append(state)
    for s in final_decision:
        name = name + s + "/"
    name = name.rstrip("/")
    final_decision = StateMeasured(temp, mass, name)
    return final_decision


def fusion_approval_voting(sensor_outputs : list[SensorOutputDict],
                         environment_states : list[State],
                         minimum_approval_mass : float = 0.3,
                         config : str = "highest",  # config:
                                                    #  - highest = returns the states with the highest value
                                                    #  - minimum_approval = returns the states with the mass over minimum_approval_mass
                         output_minimum_approval_mass : float = None     # if None: output_minimum_approval_mass == minimum_approval_mass
                                                                    # relevant only for "minimum_approval" config
                         ) -> StateMeasured:
    assert config in ["highest", "minimum_approval"]
    if output_minimum_approval_mass == None:
        output_minimum_approval_mass = minimum_approval_mass
    elif config != "minimum_approval":
        print("Output minimum approval mass will be ignored, because of the set mode ", config)
    # prepare the counter
    count_results = dict()
    for state in environment_states:
        count_results[state.name] = 0
    # each sensor votes for or against the state
    for sensor in sensor_outputs:
        for r in sensor.results:
            if r.mass > minimum_approval_mass:
                for state in r.states:
                    count_results[state.name] += 1
    # choose final decision
    final_decision = []
    if config == "highest":
    # as a final decision choose the state with highest score
        for state in count_results.keys():
            if len(final_decision) == 0 or count_results[final_decision[0]] == count_results[state]:
                final_decision.append(state)
            elif count_results[final_decision[0]] < count_results[state]:
                final_decision = [state]
    elif config == "minimum_approval":
    # as a final decision choose all the states over output_minimum_approval_mass
        for state in count_results.keys():
            if count_results[state] / len(sensor_outputs) > output_minimum_approval_mass:
                final_decision.append(state)
    # prepare final StateMeasured to return
    if config == "highest":
        mass = count_results[final_decision[0]] / len(sensor_outputs)
    elif config == "minimum_approval":
        # be aware that in minimum_approval mode, the returned mass is a minimum approval mass
        mass = output_minimum_approval_mass
    name = ""
    temp = []
    for state_name in final_decision:
        for state in environment_states:
            if state_name == state.name:
                temp.append(state)
    for s in final_decision:
        name = name + s + "/"
    name = name.rstrip("/")
    final_decision = StateMeasured(temp, mass, name)
    return final_decision


def get_borda_ranking(sensor_outputs: list[SensorOutputDict],
                environment_states: list[State]) -> dict:
    states_scores = {state.name: 0 for state in environment_states}
    num_states = len(environment_states)
    for sensor_output in sensor_outputs:
        sorted_results = sorted(
            sensor_output.results,
            key=lambda r: r.mass,
            reverse=True
        )
        current_position = 0
        for result in sorted_results:
            # Keep only states which are still available
            available_states = [
                state
                for state in result.states
                if state.name in states_scores
            ]
            # Ignore results which contain no available states
            if not available_states:
                continue
            num_tied_states = len(available_states)
            first_position = current_position
            last_position = current_position + num_tied_states - 1
            first_score = num_states - first_position - 1
            last_score = num_states - last_position - 1
            average_score = (first_score + last_score) / 2
            for state in available_states:
                states_scores[state.name] += average_score
            current_position += num_tied_states
    return states_scores


def fusion_borda_voting(sensor_outputs : list[SensorOutputDict],
                        environment_states : list[State]) -> StateMeasured:
    # get the scores for the states
    states_scores = get_borda_ranking(sensor_outputs, environment_states)
    # choose the highest scoring state
    final_decision_list = []
    for state in environment_states:
        if len(final_decision_list) == 0 or \
                states_scores[final_decision_list[0].name] == states_scores[state.name]:
            final_decision_list.append(state)
        elif states_scores[final_decision_list[0].name] > states_scores[state.name]:
            continue
        elif states_scores[final_decision_list[0].name] < states_scores[state.name]:
            final_decision_list = [state]
    # calculate and assign the mass to the decision
    max_possible_score = len(sensor_outputs) * len(environment_states)
    final_state_mass = states_scores[final_decision_list[0].name] / max_possible_score
    # return StateMeasured
    return StateMeasured(final_decision_list, final_state_mass)


def fusion_nanson_voting(sensor_outputs : list[SensorOutputDict],
                        environment_states : list[State]):
    # keep the sum of all scores assigned to the states
    scores_sum_keeper = {state.name : 0 for state in environment_states}
    num_of_iterations = 0
    highest_possible_scores_sum = 0
    # in each borda voting iteration, eliminate lowest score
    stop_condition = False
    current_available_states = deepcopy(environment_states)
    while not stop_condition:
        # get the scores for the states
        states_scores = get_borda_ranking(sensor_outputs, current_available_states)
        # keep the sum of scores to calculate mass later
        num_of_iterations += 1
        highest_possible_scores_sum += (len(current_available_states)-1) * len(sensor_outputs)
        for state in states_scores.keys():
            scores_sum_keeper[state] += states_scores[state]
        # check if scores differ 
        if len(set(states_scores.values())) == 1:
            stop_condition = True
            continue
        # eliminate the lowest score
        lowest_score = []
        for state in current_available_states:
            if len(lowest_score) == 0 or \
                    states_scores[lowest_score[0].name] == states_scores[state.name]:
                lowest_score.append(state)
            elif states_scores[lowest_score[0].name] < states_scores[state.name]:
                continue
            elif states_scores[lowest_score[0].name] > states_scores[state.name]:
                lowest_score = [state]
        new_current_available_states = []
        for state in current_available_states:
            if state.name in [s.name for s in lowest_score]:
                continue
            else:
                new_current_available_states.append(state)
        current_available_states = new_current_available_states
    # prepare the output 
    final_decision_list = []
    all_states_dict = {s.name : s for s in environment_states}
    for s_name in states_scores.keys():
        final_decision_list.append(all_states_dict[s_name])
    assigned_mass = scores_sum_keeper[final_decision_list[0].name] / highest_possible_scores_sum
    return StateMeasured(final_decision_list, assigned_mass)
