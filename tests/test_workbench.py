import os
import unittest

import numpy as np

from course_tool.workbench import Workbench


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        self.bench = Workbench()

    def run_op(self, operation, **arguments):
        return self.bench.run(operation, arguments)

    def test_regression_and_profile(self):
        table = [{"x": i, "y": 1 + 2 * i + (i % 3 - 1)*.1} for i in range(40)]
        out = self.run_op("ols", table=table, features=["x"], target="y", covariance="HC3",
                          contrast={"x": 1}, alternative="greater", null=1,
                          profile={"feature": "x", "values": [0, 10]})
        self.assertAlmostEqual(out["coefficients"]["x"]["estimate"], 2, places=2)
        self.assertLess(out["contrast"]["p"], .001)
        self.assertGreater(out["profile"]["prediction"][1], out["profile"]["prediction"][0])

    def test_quantiles_and_workflow(self):
        table = [{"x": i, "y": 2*i+(-1)**i} for i in range(31)]
        table.append({"x": 10, "y": None})
        response = self.bench.run_plan([
            {"id": "clean", "operation": "clean", "arguments": {"table": table, "missing": "drop"}},
            {"id": "fit", "operation": "quantile", "arguments": {"table": {"$ref": "clean.data"},
             "features": ["x"], "target": "y", "quantiles": [.25,.75], "test_size": .2}},
        ])
        self.assertTrue(response["complete"], response)
        result = response["steps"]["fit"]
        self.assertEqual(result["evaluation"], "test")
        self.assertTrue(set(result["train_indices"]).isdisjoint(result["evaluation_indices"]))
        self.assertAlmostEqual(result["quantiles"]["0.25"]["coef"]["x"], 2)
        self.assertAlmostEqual(result["quantiles"]["0.75"]["coef"]["x"], 2)
        self.assertEqual(self.run_op("quantile_loss", residuals=[2,-2], quantile=.75)["loss"], [1.5,.5])

    def test_boosting_and_gini(self):
        X, y = [[1],[2],[3],[4]], [0,0,1,1]
        out = self.run_op("boosting", X=X, y=y, predictions=[0]*4, eta=1)
        self.assertEqual(out["best"]["threshold"], 2.5)
        self.assertAlmostEqual(out["best"]["gain"], 2/3)
        self.assertAlmostEqual(out["best"]["left"]["weight"], -2/3)
        self.assertLess(out["updated_probabilities"][0], .5)
        self.assertGreater(out["updated_probabilities"][3], .5)
        blocked = self.run_op("boosting", X=X, y=y, predictions=[.5]*4, prediction_scale="probability", gamma=1)
        self.assertFalse(blocked["split_applied"])
        self.assertEqual(self.run_op("gini", labels=y, splits=[{"left":[0,1]}])["best"]["decrease"], .5)

    def test_matching_combinations(self):
        table = [
            {"ID": "A", "d":1,"p":.52,"y":12,"x":3},
            {"ID": "B", "d":0,"p":.50,"y":10,"x":3},
            {"ID": "C", "d":0,"p":.54,"y":14,"x":4},
            {"ID": "D", "d":1,"p":.88,"y":22,"x":9},
            {"ID": "E", "d":0,"p":.86,"y":20,"x":9},
        ]
        settings = dict(table=table, outcome="y", treatment="d", propensity="p", id_column="ID",
                        target="ATT", covariates=["x"], common=False)
        out = self.run_op("propensity_score_matching", **settings, caliper=.03, ties=True)["effects"]["ATT"]
        self.assertEqual(out["matched"], 2)
        self.assertAlmostEqual(out["estimate"], 1)
        self.assertEqual(len(out["pairs"][0]["matches"]), 2)
        for method in ("kernel", "local_linear", "radius"):
            for kernel in ("normal","epan","uniform","biweight"):
                result = self.run_op("propensity_score_matching", **settings, method=method, kernel=kernel,
                                     caliper=.08, bandwidth=.08)["effects"]["ATT"]
                self.assertGreater(result["matched"], 0)
        optimal = self.run_op("propensity_score_matching", **settings, replacement=False, assignment="optimal")
        self.assertEqual(optimal["effects"]["ATT"]["matched"], 2)

    def test_potential_outcomes_and_forest_weights(self):
        out = self.run_op("potential_outcomes", treated=[5,6,7,8], control=[2,3,5,5], treatment=[1,1,0,0])
        self.assertAlmostEqual(out["raw_difference"], out["ATT"]+out["selection_bias"])
        out = self.run_op("forest_weights", y=[8,6,3,5], treatment=[1,1,0,0], weights=[.3,.2,.1,.4])
        self.assertAlmostEqual(out["cate"], 2.6)
        alt = self.run_op("forest_weights", y=[8,6,3,5], treatment=[1,1,0,0],
                          leaves=[[0,0,0,1],[1,0,1,1]], target_leaves=[0,1])
        self.assertAlmostEqual(sum(alt["weights"]), 1)
        self.assertAlmostEqual(sum(alt["normalized_treated"]), 1)

    def test_pca_tree_forest_cluster_shared_split(self):
        rng = np.random.default_rng(42)
        table = [{"a": float(a), "b": float(b), "y": str(int(a+b>0))} for a,b in rng.normal(size=(120,2))]
        out = self.run_op("experiment", table=table, target="y", features=["a","b"], standardize=True,
                          models=[{"name":"tree","pca_components":2},{"name":"forest","params":{"n_estimators":12}},
                                  {"name":"kmeans","params":{"n_clusters":4}}],
                          positive_label="1", threshold=.4, new_table=[{"a":2,"b":3}])
        self.assertEqual(len(out["test_indices"]), 30)
        for fitted in out["models"]:
            self.assertEqual(len(fitted["predicted"]), 30)
            self.assertEqual(fitted["new_prediction"], ["1"])
        pca = self.run_op("pca", table=table, features=["a","b"], new_table=[{"a":2,"b":3}])
        self.assertAlmostEqual(sum(pca["explained_ratio"]), 1)
        clusters = self.run_op("cluster", table=table, features=["a","b"], clusters=[2,3], pca_components=2)
        self.assertEqual(len(clusters["projection"]), 120)
        self.assertEqual(len(clusters["clusters"]["2"]["labels"]), 120)
        step = self.run_op("kmeans_step", X=[[1],[2],[8],[9]], centers=[[1],[8]], iterations=10)
        self.assertEqual(step["iterations"][0]["end_centers"], [[1.5],[8.5]])

    def test_forecast_and_train_only_scale(self):
        table = [{"x":i, "z":i*2} for i in range(40)]
        windows = self.run_op("windows", table=table, columns=["x","z"], window=4, test_size=.25)
        self.assertEqual(windows["mean"], [14.5,29])
        self.assertEqual(windows["shape"], [36,4,2])
        out = self.run_op("forecast", table=table, columns=["x","z"], models=["last","ols","lstm"],
                          window=4, test_size=.25, horizon=3, epochs=3, units=4, ensemble={"ols":.8,"last":.2})
        self.assertAlmostEqual(out["models"]["ols"]["metrics"]["rmse"], 0)
        np.testing.assert_allclose(out["models"]["ols"]["future"], [[40,80],[41,82],[42,84]], atol=1e-8)
        self.assertEqual(len(out["models"]["lstm"]["training_loss"]), 3)

    def test_panel_did_and_forecast(self):
        rng = np.random.default_rng(6)
        table = [{"id": i,"year": t,"d":int(i<20 and t >= 4+i%2),
                  "y": i+3*t+2*int(i<20 and t >= 4+i%2)+rng.normal(0,.03)}
                 for i in range(35) for t in range(9)]
        out = self.run_op("did", table=table, entity="id", period="year", treatment="d", outcome="y",
                          leads=-3, lags=3)
        self.assertAlmostEqual(out["did"]["estimate"], 2, delta=.03)
        self.assertGreater(out["pretrend_joint"]["p"], .05)
        out = self.run_op("panel_forecast", table=table, entity="id", period="year", target="y",
                          cutoff=6, window=2, models=["ols","tree"])
        self.assertEqual(out["test_windows"], 105)

    def test_lstm_state_gradient(self):
        arguments = dict(x=[.7], h=[.2], c=[.4], W=[[.05,.09,.2,.15]], U=[[.1,.2,.3,.4]], b=[0]*4)
        grad = self.run_op("lstm_cell", **arguments, dh=[.8], dc=[.9])["gradients"]["x"][0]
        v1 = self.run_op("lstm_cell", **{**arguments,"x":[.700001]})
        v2 = self.run_op("lstm_cell", **{**arguments,"x":[.699999]})
        numeric = (.8*(v1["h"][0]-v2["h"][0])+.9*(v1["c"][0]-v2["c"][0]))/2e-6
        self.assertAlmostEqual(grad, numeric, places=7)

    def test_fourier_and_errors(self):
        row = self.run_op("fourier", x=[-1,0,1], harmonics=20)
        self.assertAlmostEqual(row["approximation"][1], 0)
        self.assertGreater(row["approximation"][2], .9)
        with self.assertRaises(ValueError):
            self.run_op("forest_weights", y=[8,6], treatment=[1,1], weights=[.5,.5])
        bad = self.bench.run_plan([
            {"id":"check","operation":"quantile_loss","arguments":{"residuals":[1],"quantile":.5}},
            {"id":"fail","operation":"quantile_loss","arguments":{"residuals":[],"quantile":.5}},
        ])
        self.assertFalse(bad["complete"])
        self.assertEqual(bad["failed"], "fail")
        self.assertIn("check", bad["steps"])

    @unittest.skipUnless(os.getenv("EXTRA_MODEL_TESTS"), "requires optional scientific packages")
    def test_optional_forest_and_xgboost(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(350,2))
        d = rng.binomial(1,.5,len(X))
        y = X[:,0] + (2+X[:,0])*d + rng.normal(0,.3,len(X))
        table = [{"x":a,"w":b,"D":int(z),"Y":v} for (a,b),z,v in zip(X,d,y)]
        out = self.run_op("causal_forest", table=table, outcome="Y", treatment="D", features=["x"], controls=["w"],
                          new_table=[{"x":-1},{"x":1}], trees=32)
        self.assertGreater(out["cate"][1], out["cate"][0])
        self.assertAlmostEqual(out["sample_ate"],2,delta=.6)
        fit = self.run_op("experiment", table=table, target="D", features=["x","w"],
                          models=[{"name":"xgboost","params":{"n_estimators":4}}])
        self.assertEqual(len(fit["test_indices"]),88)


if __name__ == "__main__":
    unittest.main()
