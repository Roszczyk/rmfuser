from .msif_methods.bayes_inference import fusion_with_classical_bayes_inference
from .msif_methods.dempster_shafer import fusion_with_dempster_shafer
from .msif_methods.voting_methods import fusion_approval_voting, fusion_borda_voting, \
        fusion_cumulative_voting, fusion_nanson_voting, fusion_simple_voting

class FusionLibrary:
    def __init__(self):
        self.methods = dict({
            "classical Bayes" : fusion_with_classical_bayes_inference,
            "simple voting" : fusion_simple_voting,
            "cumulative voting" : fusion_cumulative_voting,
            "approval voting" : fusion_approval_voting,
            "borda voting" : fusion_borda_voting,
            "nanson voting" : fusion_nanson_voting,
            "DST belief interval with belief focus" : (lambda x,y: fusion_with_dempster_shafer(x,y,"belief_interval_belief_focus")),
            "DST belief interval with plausibility focus" : (lambda x,y: fusion_with_dempster_shafer(x,y,"belief_interval_plausibility_focus")),
            "DST belief" : (lambda x,y: fusion_with_dempster_shafer(x,y,"highest_belief")),
            "DST plausibility" : (lambda x,y: fusion_with_dempster_shafer(x,y,"highest_plausibility")),
            "DST mass" : (lambda x,y: fusion_with_dempster_shafer(x,y,"highest_mass"))
        })