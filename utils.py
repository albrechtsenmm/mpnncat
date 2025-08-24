import numpy as np
import random
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import r2_score

def shuffle_adjacency_matrix(adj_matrix):
    """
    Shuffles an adjacency matrix by permuting its rows and columns simultaneously.

    Args:
        adj_matrix (np.ndarray): The input square adjacency matrix.

    Returns:
        np.ndarray: The shuffled adjacency matrix.
    """
    if adj_matrix.shape[0] != adj_matrix.shape[1]:
        raise ValueError("Input matrix must be square (an adjacency matrix).")

    num_nodes = adj_matrix.shape[0]

    # Generate a random permutation of node indices
    permutation = list(range(num_nodes))
    random.shuffle(permutation)

    # Convert the list to a NumPy array for advanced indexing
    permutation = np.array(permutation)

    # Apply the permutation to rows and columns
    # adj_matrix[permutation, :] reorders rows
    # adj_matrix[:, permutation] reorders columns
    shuffled_adj_matrix = adj_matrix[permutation, :][:, permutation]

    return shuffled_adj_matrix



def are_graphs_equivalent(graph1_adj_matrix, graph2_adj_matrix, graph_type='undirected'):
    """
    Checks if two graphs, represented by their adjacency matrices, are equivalent (isomorphic).

    Args:
        graph1_adj_matrix (np.ndarray): The adjacency matrix of the first graph.
        graph2_adj_matrix (np.ndarray): The adjacency matrix of the second graph.
        graph_type (str): 'undirected' for undirected graphs (default), 'directed' for directed graphs.

    Returns:
        bool: True if the graphs are isomorphic, False otherwise.
    """
    if graph1_adj_matrix.shape != graph2_adj_matrix.shape:
        print("Graphs cannot be isomorphic: they have different numbers of nodes.")
        return False

    if graph_type == 'undirected':
        G1 = nx.from_numpy_array(graph1_adj_matrix)
        G2 = nx.from_numpy_array(graph2_adj_matrix)
    elif graph_type == 'directed':
        G1 = nx.from_numpy_array(graph1_adj_matrix, create_using=nx.DiGraph)
        G2 = nx.from_numpy_array(graph2_adj_matrix, create_using=nx.DiGraph)
    else:
        raise ValueError("Invalid graph_type. Must be 'undirected' or 'directed'.")

    # Use networkx's built-in isomorphism checker
    # For basic isomorphism (structure only)
    return nx.is_isomorphic(G1, G2)



def plot_multitarget_results(eq_targets, eq_preds, ax_targets, ax_preds):
    # --- 1. Equatorial bond length parity plot ---
    plt.figure(figsize=(7,6))
    plt.scatter(eq_targets, eq_preds, alpha=0.6)
    plt.plot([eq_targets.min(), eq_targets.max()],
             [eq_targets.min(), eq_targets.max()], 'r--', lw=2)
    plt.xlabel("Actual Eq BL")
    plt.ylabel("Predicted Eq BL")
    plt.title(f"Equatorial BL (R² = {r2_score(eq_targets, eq_preds):.3f})")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- 2. Equatorial residual histogram ---
    eq_res = eq_preds - eq_targets
    plt.figure(figsize=(7,6))
    plt.hist(eq_res, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Equatorial Residuals")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- 3. Axial bond length parity plot ---
    plt.figure(figsize=(7,6))
    plt.scatter(ax_targets, ax_preds, alpha=0.6)
    plt.plot([ax_targets.min(), ax_targets.max()],
             [ax_targets.min(), ax_targets.max()], 'r--', lw=2)
    plt.xlabel("Actual Ax BL")
    plt.ylabel("Predicted Ax BL")
    plt.title(f"Axial BL (R² = {r2_score(ax_targets, ax_preds):.3f})")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- 4. Axial residual histogram ---
    ax_res = ax_preds - ax_targets
    plt.figure(figsize=(7,6))
    plt.hist(ax_res, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Axial Residuals")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
