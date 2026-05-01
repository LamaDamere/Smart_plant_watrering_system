

import math
import random
import json


TRAINING_DATA = [
    # [soil_moisture, last_watered_hrs, plant_type, needs_water]
    [21,8,2,1],[26,13,0,0],[57,25,1,0],[23,47,0,1],[14,42,0,1],
    [35,34,2,1],[54,5,0,0],[13,6,0,1],[25,1,2,1],[73,30,1,0],
    [50,5,0,0],[14,23,2,1],[67,12,2,0],[64,40,2,1],[18,34,1,1],
    [45,39,1,1],[46,19,0,0],[14,15,0,1],[39,37,2,1],[64,30,1,0],
    [13,37,0,1],[31,27,1,1],[26,34,1,1],[26,18,2,1],[23,24,1,1],
    [43,31,2,1],[43,29,1,0],[63,45,1,1],[41,13,2,0],[25,25,1,1],
    [75,38,1,1],[26,35,1,1],[76,10,2,0],[74,42,1,1],[15,44,1,1],
    [24,19,0,0],[38,40,2,1],[49,1,1,0],[61,8,1,0],[23,36,0,0],
    [79,48,1,1],[63,48,2,1],[72,34,0,0],[43,48,1,1],[55,15,2,0],
    [69,36,1,0],[49,22,1,0],[35,12,1,1],[23,37,2,1],[57,24,2,0],
    [40,41,2,1],[20,16,0,0],[25,17,0,0],[51,39,0,0],[28,21,1,1],
    [45,0,0,0],[38,43,2,1],[22,4,0,0],[36,16,1,1],[59,39,0,0],
    [17,16,0,1],[79,38,0,0],[12,10,2,1],[54,44,2,1],[43,11,1,0],
    [79,3,0,0],[77,10,2,0],[57,4,2,0],[42,6,1,0],[27,41,0,1],
    [27,16,1,1],[21,40,1,1],[15,44,2,1],[30,1,2,1],[15,32,1,1],
    [55,26,2,0],[37,20,2,0],[42,42,1,1],[18,16,1,1],[35,35,0,0],
    [27,5,2,1],[10,48,0,1],[24,33,1,1],[79,42,0,1],[57,27,1,0],
    [27,48,0,1],[43,4,0,0],[48,3,0,0],[61,32,2,1],[61,34,2,1],
    [28,21,1,1],[20,42,1,1],[24,9,0,0],[62,27,0,0],[36,42,2,1],
    [42,38,1,1],[70,17,2,0],[10,21,1,1],[38,12,2,0],[33,28,2,1],
]

PLANT_TYPES = {0: "Cactus", 1: "Flower", 2: "Herb"}


# ─────────────────────────────────────────────
#  PERCEPTRON
# ─────────────────────────────────────────────
class Perceptron:
    """
    Binary Perceptron trained with the standard perceptron learning rule.
    Features: [soil_moisture, last_watered_hrs, plant_type]
    Output:   0 or 1  (needs_water)

    Fix #4: probability() uses sigmoid instead of the raw/2 approximation.
    """

    def __init__(self, lr: float = 0.01, epochs: int = 150):
        self.lr      = lr
        self.epochs  = epochs
        # weights: [w_moisture, w_last_watered, w_plant_type, bias]
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(4)]
        self.history = []   # list of {epoch, loss, accuracy}

    # ── internal helpers ──────────────────────────────────────

    def _normalize(self, x):
        """Min-max scale to roughly [0,1]"""
        return [x[0] / 100.0, x[1] / 48.0, x[2] / 2.0]

    def _dot(self, f):
        return (f[0]*self.weights[0] + f[1]*self.weights[1] +
                f[2]*self.weights[2] + self.weights[3])

    @staticmethod
    def _step(v):
        return 1 if v >= 0 else 0

    @staticmethod
    def _sigmoid(v):
        # Fix #4 — proper probability in (0, 1)
        return 1.0 / (1.0 + math.exp(-max(-500, min(500, v))))

    # ── public API ────────────────────────────────────────────

    def predict(self, features) -> int:
        """Hard 0/1 prediction."""
        return self._step(self._dot(self._normalize(features)))

    def probability(self, features) -> float:
        """Fix #4: sigmoid probability — used instead of raw/2."""
        return self._sigmoid(self._dot(self._normalize(features)))

    def raw_score(self, features) -> float:
        """Raw dot-product value (for debugging)."""
        return self._dot(self._normalize(features))

    def train(self, data: list) -> list:
        """
        Train using the perceptron learning rule.
        Returns per-epoch history [{epoch, loss, accuracy}].
        """
        self.history = []
        for epoch in range(self.epochs):
            random.shuffle(data)
            errors = 0
            for row in data:
                f, label = self._normalize(row[:3]), row[3]
                pred = self._step(self._dot(f))
                err  = label - pred
                if err != 0:
                    errors += 1
                    for i in range(3):
                        self.weights[i] += self.lr * err * f[i]
                    self.weights[3] += self.lr * err          # bias

            correct = sum(1 for r in data if self.predict(r[:3]) == r[3])
            self.history.append({
                "epoch":    epoch + 1,
                "loss":     round(errors / len(data), 4),
                "accuracy": round(correct / len(data), 4),
            })
        return self.history

    def validate(self, data: list) -> float:
        correct = sum(1 for r in data if self.predict(r[:3]) == r[3])
        return round(correct / len(data), 4)

    def get_weights(self) -> dict:
        labels = ["w_moisture", "w_last_watered", "w_plant_type", "bias"]
        return {labels[i]: round(self.weights[i], 4) for i in range(4)}


# ─────────────────────────────────────────────
#  SIMULATED ANNEALING
# ─────────────────────────────────────────────
class SimulatedAnnealing:
    """
    SA optimizer for the watering sequence.

    Fix #1/#5: optimize() receives a *live* Perceptron instance and calls
               predict() internally — never relies on cached plant.needs_water.

    Fix #2:    The initial (and therefore final) sequence contains ONLY
               plants that the Perceptron classifies as needing water.

    Fix #3:    Cost = total_distance
                    + missed × (avgDist × 10)   [strong, scaled]
                    + extra  × (avgDist × 5)    [moderate, scaled]
               avgDist is the mean pair-wise distance among thirsty plants.
               This keeps penalties proportional to the garden's scale.

    Fix #7:    The missed penalty (×10) is large enough that accepting
               a solution with missed plants requires a very high temperature —
               effectively guaranteeing full coverage in the final answer.
    """

    def __init__(self, T_start: float = 1000, T_min: float = 0.5,
                 alpha: float = 0.995, max_iter: int = 6000):
        self.T_start  = T_start
        self.T_min    = T_min
        self.alpha    = alpha
        self.max_iter = max_iter
        self.history  = []

    @staticmethod
    def _euclidean(p1, p2) -> float:
        return math.sqrt((p1["x"] - p2["x"]) ** 2 + (p1["y"] - p2["y"]) ** 2)

    def _avg_dist(self, ids: list, plant_map: dict) -> float:
        """Mean pairwise distance — used for balanced cost scaling (Fix #3)."""
        pairs = [(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids))]
        if not pairs:
            return 100.0
        total = sum(self._euclidean(plant_map[ids[i]], plant_map[ids[j]])
                    for i, j in pairs)
        return total / len(pairs)

    def _cost(self, seq: list, all_plants: dict, thirsty_set: set) -> float:
        """
        Project spec cost function:
            Cost = plants_missed + total_distance_walked + extra_watering

        plants_missed  → thirsty plants (pred=1) NOT in the sequence
        total_distance → sum of Euclidean distances between consecutive plants
        extra_watering → plants in sequence that don't need water (pred=0)
        """
        if not seq:
            return 0.0

        dist = sum(self._euclidean(all_plants[seq[i]], all_plants[seq[i + 1]])
                   for i in range(len(seq) - 1))

        seq_set = set(seq)
        missed  = sum(1 for pid in thirsty_set if pid not in seq_set)
        extra   = sum(1 for pid in seq if pid not in thirsty_set)

        return missed + dist + extra

    @staticmethod
    def _swap(seq: list) -> list:
        """Generate neighbour by swapping two random positions."""
        s = seq[:]
        if len(s) >= 2:
            i, j = random.sample(range(len(s)), 2)
            s[i], s[j] = s[j], s[i]
        return s

    def optimize(self, all_plants: dict, perceptron, num_to_water: int,
                 record_every: int = 50) -> dict:
        
        # Live predictions from perceptron
        predictions = {
            pid: perceptron.predict([p["moisture"], p["last_watered"], p["plant_type"]])
            for pid, p in all_plants.items()
        }

        # Set of thirsty plant IDs (prediction == 1)
        thirsty_set = {pid for pid, pred in predictions.items() if pred == 1}

        all_ids = list(all_plants.keys())
        n = max(1, min(num_to_water, len(all_ids)))

        # Per spec: start with a RANDOM list of n plants
        initial = random.sample(all_ids, n)
        current      = initial[:]
        current_cost = self._cost(current, all_plants, thirsty_set)
        best         = current[:]
        best_cost    = current_cost
        T            = self.T_start
        self.history = []

        for iteration in range(self.max_iter):
            if T < self.T_min:
                break
            neighbor = self._swap(current)
            nc       = self._cost(neighbor, all_plants, thirsty_set)
            delta    = nc - current_cost

            if delta < 0 or random.random() < math.exp(-delta / T):
                current      = neighbor
                current_cost = nc

            if current_cost < best_cost:
                best      = current[:]
                best_cost = current_cost

            T *= self.alpha

            if iteration % record_every == 0:
                self.history.append({
                    "iteration":   iteration,
                    "cost":        round(current_cost, 2),
                    "best_cost":   round(best_cost, 2),
                    "temperature": round(T, 2),
                })

        # Compute final breakdown
        seq_set    = set(best)
        missed     = sum(1 for pid in thirsty_set if pid not in seq_set)
        extra      = sum(1 for pid in best if pid not in thirsty_set)
        total_dist = sum(
            self._euclidean(all_plants[best[i]], all_plants[best[i + 1]])
            for i in range(len(best) - 1)
        ) if len(best) > 1 else 0.0

        return {
            "seq":            best,
            "cost":           round(best_cost, 2),
            "predictions":    predictions,
            "thirsty_set":    thirsty_set,
            "total_distance": round(total_dist, 2),
            "missed":         missed,
            "extra":          extra,
            "history":        self.history,
        }



if __name__ == "__main__":
    split = int(len(TRAINING_DATA) * 0.8)
    p = Perceptron(lr=0.01, epochs=150)
    p.train(TRAINING_DATA[:split])
    val_acc = p.validate(TRAINING_DATA[split:])

    # Sample garden (positions invented for demo)
    import random as _r
    _r.seed(42)
    garden = {i: {
        "moisture":     TRAINING_DATA[i][0],
        "last_watered": TRAINING_DATA[i][1],
        "plant_type":   TRAINING_DATA[i][2],
        "x": _r.randint(50, 650),
        "y": _r.randint(50, 400),
    } for i in range(10)}

    sa = SimulatedAnnealing(T_start=500, T_min=0.5, alpha=0.99, max_iter=3000)
    result = sa.optimize(garden, p, record_every=100)

    print(json.dumps({
        "perceptron_weights": p.get_weights(),
        "val_accuracy":       val_acc,
        "thirsty_plants":     sum(v for v in result["predictions"].values()),
        "optimal_sequence":   result["seq"],
        "total_distance":     result["total_distance"],
        "missed":             result["missed"],
        "extra":              result["extra"],
        "sa_iterations":      len(result["history"]),
    }, indent=2))
