from src.sensor import ComputerVision
from src.states import StateMeasured, State
from src.environment import Environment

def TEST_ComputerVisionSensor_001():
    states = [State("1", 0.5), State("2", 0.5)]
    environment = Environment(states)

    def mock_function(environment):
        return [StateMeasured([states[0]], 0.6), StateMeasured([states[1]], 0.4)]

    cv_sensor = ComputerVision("mock", mock_function, states)

    print([(x.friendly_name, x.mass) for x in cv_sensor.get_states_probabilities(environment)])

TEST_ComputerVisionSensor_001()