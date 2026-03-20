import torch
import torch.nn as nn
import numpy as np
import itertools
import json
import time
import matplotlib.pyplot as plt




np.random.seed(42)
X = np.random.rand(200, 5)
y = X @ np.array([10000, 20000, 15000, 30000, 25000]) + 5000

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)




class HousingModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.model(x)




def run_experiment(X_tensor, y_tensor, lr, hidden_size, epochs):
    start_time = time.time()


    torch.manual_seed(42)
    indices = torch.randperm(len(X_tensor))
    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    split = int(0.8 * len(X_tensor))
    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]

    model = HousingModel(X_tensor.shape[1], hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()



    for epoch in range(epochs):
        preds = model(X_train)
        loss = loss_fn(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()



    with torch.no_grad():
        test_preds = model(X_test).numpy().flatten()

    test_actual = y_test.numpy().flatten()

    mae = np.mean(np.abs(test_actual - test_preds))

    ss_res = np.sum((test_actual - test_preds) ** 2)
    ss_tot = np.sum((test_actual - np.mean(test_actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    duration = time.time() - start_time

    return {
        "lr": lr,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "train_loss": float(loss.item()),
        "test_mae": float(mae),
        "test_r2": float(r2),
        "time_sec": duration
    }



learning_rates = [0.0001, 0.001, 0.01]
hidden_sizes = [16, 32, 64, 128]
epochs_list = [50, 100, 200]



results = []

for lr, hs, ep in itertools.product(learning_rates, hidden_sizes, epochs_list):
    print(f"Running: lr={lr}, hidden={hs}, epochs={ep}")
    res = run_experiment(X_tensor, y_tensor, lr, hs, ep)
    results.append(res)



with open("experiments.json", "w") as f:
    json.dump(results, f, indent=4)



sorted_results = sorted(results, key=lambda x: x["test_mae"])

print("\nTop 10 Experiments:")
print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")

for i, r in enumerate(sorted_results[:10]):
    print(f"{i+1:>4} | {r['lr']} | {r['hidden_size']} | {r['epochs']} | {r['test_mae']:.2f} | {r['test_r2']:.2f} | {r['time_sec']:.2f}")

 

lrs = [r["lr"] for r in results]
maes = [r["test_mae"] for r in results]

plt.figure()
plt.scatter(lrs, maes)
plt.xscale("log")
plt.xlabel("Learning Rate")
plt.ylabel("Test MAE")
plt.title("MAE vs Learning Rate")

plt.savefig("experiment_summary.png")
plt.show()