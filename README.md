# 🌿 Smart Plant Watering Scheduler
**Perceptron + Simulated Annealing — Built from Scratch**
An-Najah National University · AI Course Project

---

## Project Structure

```
project/
├── ai_core.py      ← Perceptron & SA algorithms (pure Python, no ML libs)
├── app.py          ← Flask REST API backend
├── index.html      ← Full GUI (runs standalone OR via Flask)
├── requirements.txt
└── README.md
```

---

## How to Run

### Option A — Standalone HTML (Recommended for demo)
Simply open `index.html` in any modern browser.
Everything (Perceptron + SA) runs in JavaScript — **no server needed**.

### Option B — Full Stack (Python backend)

1. **Install dependencies**
   ```bash
   pip install flask
   ```

2. **Start the server**
   ```bash
   python app.py
   ```

3. Open [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Usage Guide

### Tab 1 — 📊 Dataset
View the 40 labeled training samples used to train the Perceptron.

### Tab 2 — 🧠 Perceptron
- Adjust **learning rate** and **epochs** with sliders
- Click **Train Perceptron** → see weights, accuracy, loss curve
- Use **Test Perceptron** to manually predict a single plant

### Tab 3 — 🌱 Garden
- **Click on the map** to pick a position, then fill in plant features
- Or click **Load Sample** for 8 pre-built plants
- Click **Run Perceptron on All Plants** to classify all

### Tab 4 — ⚡ SA Optimizer
- Tune temperature, cooling rate (α), and iterations
- Click **Run Optimization** → see cost convergence chart, step log, optimal order

### Tab 5 — 🗺️ Results
- Visual map with numbered path and arrows
- Summary + recommendations

---

## Algorithm Details

### Perceptron (from scratch)
- **Input features:** soil moisture, hours since last watered, plant type
- **Normalization:** moisture/100, hours/48, type/2
- **Learning rule:** w ← w + lr × (label − prediction) × feature
- **Activation:** step function (threshold at 0)
- No NumPy, no scikit-learn.

### Simulated Annealing (from scratch)
- **Cost function:** total_distance + 100×missed + 50×extra_watering
- **Neighbor generation:** swap two random positions in sequence
- **Acceptance:** accept if ΔCost < 0, else accept with P = exp(−ΔCost/T)
- **Cooling:** T ← T × α each iteration
- No optimization libraries used.

---

## Constraints Respected
✅ No ML libraries (NumPy, scikit-learn, TensorFlow, etc.)
✅ No optimization libraries (scipy, etc.)
✅ Perceptron trained from scratch using the learning rule
✅ SA implemented from scratch with swap neighbors
✅ GUI visualizes: dataset, learning curve, garden map, SA convergence, optimal path
