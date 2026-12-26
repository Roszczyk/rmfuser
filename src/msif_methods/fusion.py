from ..states import State, StateMeasured
from ..sensor import SensorOutputDict

class Fusion:
    def __init__(self, environment_states : list[State]):
        self.env_states = environment_states

    def run_fusion(sensor_outputs : list[SensorOutputDict]) -> list[StateMeasured]:
        raise Exception("`run_fusion()` function should be overwritten by the child class")