import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from dowhy import gcm  

np.random.seed(42)

G = nx.DiGraph()
edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D'), ('D', 'E')]
G.add_edges_from(edges)

pos = nx.spring_layout(G, seed=42)
plt.figure(figsize=(6, 4))
nx.draw(G, pos, with_labels=True, node_size=2000, node_color="lightblue", arrowsize=20)
plt.title("Causal DAG")
plt.show()

N = 1000
data = pd.DataFrame()
data['A'] = np.random.normal(0, 1, N)
data['B'] = 2 * data['A'] + np.random.normal(0, 0.5, N)
data['C'] = -1 * data['A'] + np.random.normal(0, 0.5, N)
data['D'] = 0.5 * data['B'] + 0.5 * data['C'] + np.random.normal(0, 0.5, N)
data['E'] = 3 * data['D'] + np.random.normal(0, 1, N)

model = gcm.InvertibleStructuralCausalModel(G)  

gcm.auto.assign_causal_mechanisms(model, data)

gcm.fit(model, data)
print(data.head())

# data.to_csv("synthetic_dataset.csv", index=False)
