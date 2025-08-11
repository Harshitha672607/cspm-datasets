import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


np.random.seed(42)

#Create DAG using networkx
G = nx.DiGraph()
edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D'), ('D', 'E')]
graph = G.add_edges_from(edges)

# visualize DAG
pos = nx.spring_layout(G, seed=42)
plt.figure(figsize=(6, 4))
nx.draw(G, pos, with_labels=True, node_size=2000, node_color="lightblue", arrowsize=20)
plt.title("Causal DAG")
plt.show()


#Generate synthetic dataset
N = 1000  # number of samples
data = pd.DataFrame()
data['A'] = np.random.normal(0, 1, N)
data['B'] = 2 * data['A'] + np.random.normal(0, 0.5, N)
data['C'] = -1 * data['A'] + np.random.normal(0, 0.5, N)
data['D'] = 0.5 * data['B'] + 0.5 * data['C'] + np.random.normal(0, 0.5, N)
data['E'] = 3 * data['D'] + np.random.normal(0, 1, N)

# To show thw data
print(data.head())

# Save to CSV
data.to_csv("synthetic_dataset.csv", index=False)