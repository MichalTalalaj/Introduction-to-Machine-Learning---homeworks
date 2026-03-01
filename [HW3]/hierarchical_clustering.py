import numpy as np


# funkcja do odległości euklidesowej między dwoma punktami

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b)**2))


# funkcja do odległości między clusterami

def cluster_distance(cluster1, cluster2, D):
    min_dist = float('inf')
    for i in cluster1:
        for j in cluster2:
            if D[i][j] < min_dist:
                min_dist = D[i][j]
    return min_dist



def hierarchical_clustering(X, n_clusters):
    
    # błędny input
    if not isinstance(X, np.ndarray):
        raise ValueError("X musi być tablicą numpy")
    if X.ndim != 2:
        raise ValueError("X musi być macierzą 2D")
    if not isinstance(n_clusters, int):
        raise ValueError("n_clusters musi być liczbą całkowitą")
    if n_clusters < 1 or n_clusters > X.shape[0]:
        raise ValueError(f"n_clusters musi być w zakresie [1, {X.shape[0]}]")
    
    # definicja pierwszego zbioru skupień
    # każdy z n punktów dostaje swój indeks odnoszący się do skupienia
    n = X.shape[0]
    clusters = [[i] for i in range(n)]


    # tworzymy początkową macierz odległości
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            dist = euclidean_distance(X[i], X[j])
            D[i, j] = dist
            D[j, i] = dist
        D[i, i] = np.inf  # diagonala = inf, inaczej punkt będzie próbował się złączyć z samym sobą


    current_distances = D.copy()
    while len(clusters) > n_clusters:

        # szukamy pary skupień o najmniejszej odległości
        min_dist = np.inf
        merge_i, merge_j = -1, -1
        for i in range(len(clusters)):
            for j in range(i+1, len(clusters)): # unikanie powtórzeń
                dist = np.inf
                for idx_i in clusters[i]:
                    for idx_j in clusters[j]:
                        if current_distances[idx_i, idx_j] < dist:
                            dist = current_distances[idx_i, idx_j]
                
                if dist < min_dist:
                    min_dist = dist
                    merge_i, merge_j = i, j

        # łączymy znalezione skupienia
        new_cluster = clusters[merge_i] + clusters[merge_j]

        # ze starej listy usuwamy merge_i i merge_j, dodajemy nowe skupienie
        if merge_i < merge_j:
            del clusters[merge_j]
            del clusters[merge_i]
        else:
            del clusters[merge_i]
            del clusters[merge_j]

        clusters.append(new_cluster)

        ## tworzymy nową macierz odległości

        new_n = len(clusters)
        new_distances = np.full((n, n), np.inf)
        
        # ponownie obliczamy odległości między skupieniami
        # jest to KOSZMARNIE źle zoptymalizowane, ale działa
        for i in range(new_n):
            for j in range(i+1, new_n):
                min_dist_ij = np.inf
                for idx_i in clusters[i]:
                    for idx_j in clusters[j]:
                        if current_distances[idx_i, idx_j] < min_dist_ij:
                            min_dist_ij = current_distances[idx_i, idx_j]
                
                for idx_i in clusters[i]:
                    for idx_j in clusters[j]:
                        new_distances[idx_i, idx_j] = min_dist_ij
                        new_distances[idx_j, idx_i] = min_dist_ij
        
        current_distances = new_distances
    
    # Przypisz etykiety
    labels = np.zeros(n, dtype=int)
    for cluster_idx, cluster in enumerate(clusters):
        for point_idx in cluster:
            labels[point_idx] = cluster_idx
    
    return labels.tolist()


# test 
if __name__ == "__main__":
    print("Test 1: Prosty przypadek 2D")
    X1 = np.array([[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [8.0, 8.0], [1.0, 0.6], [9.0, 11.0]])
    labels1 = hierarchical_clustering(X1, n_clusters=2)
    print(f"Punkty:\n{X1}")
    print(f"Etykiety dla n_clusters=2: {labels1}")

    print("\n" + "="*50 + "\n")

    print("Test 2: Ten sam przypadek, ale 3 skupienia")
    labels2 = hierarchical_clustering(X1, n_clusters=3)
    print(f"Etykiety dla n_clusters=3: {labels2}")

    print("\n" + "="*50 + "\n")

    print("Test 3: Przykład z jednowymiarowymi danymi")
    X2 = np.array([[1.0], [1.5], [2.0], [5.0], [6.0]]) 
    labels3 = hierarchical_clustering(X2, n_clusters=2)
    print(f"Punkty (1D jako 2D):\n{X2}")
    print(f"Etykiety: {labels3}")

    print("\n" + "="*50 + "\n")

    print("Test 4: Sprawdzenie błędnych danych wejściowych")
    try:
        hierarchical_clustering(np.array([1.0, 1.5, 2, 5.0, 6.0]), n_clusters=3)
    except ValueError as e:
        print(f"Poprawnie złapany błąd: {e}")


    print("Wielki dzień dla bezrobotnych - wszystko działa!")