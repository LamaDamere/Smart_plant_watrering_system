"""
Smart Plant Watering Scheduler — Flask Backend
REST API for the HTML GUI — all 7 fixes applied via ai_core.py
"""

from flask import Flask, request, jsonify, send_from_directory
import math, random, json
from ai_core import Perceptron, SimulatedAnnealing, TRAINING_DATA

app = Flask(__name__, static_folder=".")

# ── Global state ──────────────────────────────
perceptron   = None
is_trained   = False
plants       = {}    # {id: plant_dict}  — dict for O(1) lookup
_id_counter  = 0     # Fix #6: monotonically increasing, never reused


# ── Helpers ───────────────────────────────────
def _next_id():
    global _id_counter
    _id_counter += 1
    return _id_counter


def _live_predict(p_dict):
    """Fix #1/#5: always call perceptron live, never read cached value."""
    if not is_trained:
        return None
    return perceptron.predict([p_dict["moisture"], p_dict["last_watered"], p_dict["plant_type"]])


# ── Routes ────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/train", methods=["POST"])
def train():
    global perceptron, is_trained
    data   = request.get_json(silent=True) or {}
    lr     = float(data.get("lr", 0.01))
    epochs = int(data.get("epochs", 150))

    perceptron = Perceptron(lr=lr, epochs=epochs)
    split      = int(len(TRAINING_DATA) * 0.8)
    history    = perceptron.train(TRAINING_DATA[:split])
    val_acc    = perceptron.validate(TRAINING_DATA[split:])
    is_trained = True

    # Fix #1/#5: refresh all plant predictions immediately after (re-)training
    for p in plants.values():
        p["needs_water"] = _live_predict(p)

    return jsonify({
        "weights":     perceptron.get_weights(),
        "history":     history,
        "val_accuracy": val_acc,
        "train_size":  split,
        "val_size":    len(TRAINING_DATA) - split,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if not is_trained:
        return jsonify({"error": "Perceptron not trained yet"}), 400
    data     = request.get_json()
    features = [float(data["moisture"]), float(data["last_watered"]), float(data["plant_type"])]
    pred     = perceptron.predict(features)
    prob     = perceptron.probability(features)   # Fix #4: sigmoid probability
    raw      = perceptron.raw_score(features)
    return jsonify({
        "prediction":  pred,
        "needs_water": bool(pred),
        "probability": round(prob, 4),            # Fix #4
        "raw_score":   round(raw, 4),
    })


@app.route("/api/plants", methods=["GET"])
def get_plants():
    return jsonify(list(plants.values()))


@app.route("/api/plants", methods=["POST"])
def add_plant():
    data  = request.get_json()
    pid   = _next_id()   # Fix #6: monotonic, never reused
    plant = {
        "id":           pid,
        "name":         data.get("name", f"Plant {pid}"),
        "x":            float(data["x"]),
        "y":            float(data["y"]),
        "moisture":     float(data["moisture"]),
        "last_watered": float(data["last_watered"]),
        "plant_type":   int(data["plant_type"]),
        "needs_water":  None,
    }
    plant["needs_water"] = _live_predict(plant)   # Fix #1
    plants[pid] = plant
    return jsonify(plant), 201


@app.route("/api/plants/<int:pid>", methods=["DELETE"])
def delete_plant(pid):
    plants.pop(pid, None)
    return jsonify({"ok": True})


@app.route("/api/plants/clear", methods=["POST"])
def clear_plants():
    plants.clear()
    return jsonify({"ok": True})


@app.route("/api/plants/predict_all", methods=["POST"])
def predict_all():
    """Fix #1/#5: re-run live perceptron on every plant."""
    if not is_trained:
        return jsonify({"error": "Train first"}), 400
    for p in plants.values():
        p["needs_water"] = _live_predict(p)
    return jsonify(list(plants.values()))


@app.route("/api/optimize", methods=["POST"])
def optimize():
    if not plants:
        return jsonify({"error": "No plants added"}), 400
    if not is_trained:
        return jsonify({"error": "Train perceptron first"}), 400

    data         = request.get_json(silent=True) or {}
    t_start      = float(data.get("T_start",      1000))
    t_min        = float(data.get("T_min",         0.5))
    alpha        = float(data.get("alpha",        0.995))
    max_iter     = int  (data.get("max_iter",      6000))
    # Per project spec: user selects number of plants to water
    num_to_water = int  (data.get("num_to_water", len(plants)))

    optimizer = SimulatedAnnealing(T_start=t_start, T_min=t_min,
                                   alpha=alpha, max_iter=max_iter)

    # Pass perceptron live + user-selected count
    result = optimizer.optimize(plants, perceptron, num_to_water, record_every=100)

    # Sync plant.needs_water with fresh predictions
    for pid, pred in result["predictions"].items():
        if pid in plants:
            plants[pid]["needs_water"] = pred

    ordered = [plants[pid] for pid in result["seq"] if pid in plants]

    return jsonify({
        "optimal_sequence":  result["seq"],
        "ordered_plants":    ordered,
        "best_cost":         result["cost"],
        "total_distance":    result["total_distance"],
        "plants_missed":     result["missed"],
        "extra_watering":    result["extra"],
        "predictions":       result["predictions"],
        "history":           result["history"],
    })


@app.route("/api/training_data", methods=["GET"])
def get_training_data():
    return jsonify(TRAINING_DATA)


if __name__ == "__main__":
    print("🌿 Smart Plant Watering Scheduler → http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
