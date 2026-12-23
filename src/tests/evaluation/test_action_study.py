import unittest
from src.scripts.studies import action_study as study


class ActionStudy(unittest.TestCase):
    @staticmethod
    def history(key, *actions):
        return [dict(observed=a,keys=[a] if a else [],digest=key) for a in actions]

    def test_blind_exclusion_and_future_append(self):
        manuscript = [("1","Ira rescued Sara."),("2","Sara protected Ira."),("3","Ira disappeared.")]
        past = study.prefix_of(manuscript[:2], "en", "Prose")
        refs = {k:self.history(k, "rescue", "protection") for k in ("a","b")}
        refs["copy"] = self.history(past[0]["digest"], "rescue","betrayal")
        refs["relative"] = self.history("other", "rescue","betrayal")
        result = study.predict(past,refs,{"relative"})
        self.assertEqual(result["support"], 2)
        self.assertEqual(result["forecast"],"protection")
        self.assertEqual(study.story_signals.continuation(past,refs,{"relative"})["supporting_titles"], ["a","b"])
        for changed in (manuscript, manuscript[:2]+[("3","Sara attacked Ira."),("4","Sara escaped.")]):
            seq = study.prefix_of(changed, "en", "Prose")
            self.assertEqual(study.predict(seq[:2],refs,{"relative"}),result)

    def test_no_outcome_is_not_a_miss(self):
        r = study.predict(self.history("draft",None),{})
        score = study.summarize([dict(r,title=1,actual=value) for value in (None,"rescue")])
        self.assertEqual((score["missing"], score["forecast"]["abstained"], score["forecast"]["incorrect"]),
                         (1,1,0))
