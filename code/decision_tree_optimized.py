import numpy as np

class Node:
    """Classe représentant un noeud de l'arbre de décision"""
    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
  
class BaseDecisionTree:
    def __init__(self, max_depth=8, max_features=None):
        self.root = None
        self.max_depth = max_depth
        self.max_features = max_features
        
    def _calculate_leaf_value(self, y):
        raise NotImplementedError
    
    def _compute_split_gains(self, y_sorted):
        """Renvoie un tableau de taille n - 1 : gain[i] correspond à la coupure entre i et i + 1."""
        raise NotImplementedError
         
    def _split(self, X_column, threshold):
        """Renvoie les indices des données qui vont à gauche ou à droite de l'arbre, par rapport au seuil"""
        mask = X_column <= threshold
        return mask, ~mask
        
    def _best_split_for_feature(self, X_col_sorted, y_sorted):
        """Renvoie le meilleur gain d'information et le meilleur seuil pour une feature donnée"""
        best_gain, best_threshold = -1, None
        
        # Indices i valides : dernière occurrence de chaque valeur unique sauf la dernière (ignore les doublons)
        valid_idx = np.where(X_col_sorted[:-1] != X_col_sorted[1:])[0]
        
        if len(valid_idx) != 0:
            gains = self._compute_split_gains(y_sorted)
            valid_gains = gains[valid_idx]
            best_pos = np.argmax(valid_gains)
            best_idx = valid_idx[best_pos]
            best_gain = valid_gains[best_pos]
            best_threshold = X_col_sorted[best_idx]
            
        return best_gain, best_threshold
        
    def _get_best_split(self, X, y):
        """Renvoie la meilleure division du noeud parent en comparant les gains d'information"""
        n_features = X.shape[1]
        
        # Déterminer quelles variables on a le droit de tester à ce noeud
        if self.max_features is None:
            features_indices = range(n_features)
        else:
            if self.max_features == "sqrt":
                n_select = max(1, int(np.sqrt(n_features)))
            elif self.max_features == "log2":
                n_select = max(1, int(np.log2(n_features)))
            else:
                n_select = n_features
            # Tirage aléatoire des m variables
            features_indices = np.random.choice(n_features, size=n_select, replace=False)
        
        # On cherche la meilleure coupure parmi les features sélectionnées
        best_gain = -1
        best_feature_idx = None
        best_threshold = None
        
        for feature_idx in features_indices:
            X_col = X[:,feature_idx]
            sorted_idx = np.argsort(X_col)
            X_col_sorted, y_sorted = X_col[sorted_idx], y[sorted_idx]
            
            gain, threshold = self._best_split_for_feature(X_col_sorted, y_sorted)  
            
            if gain > best_gain:
                best_gain = gain
                best_feature_idx = feature_idx
                best_threshold = threshold
                    
        return best_gain, best_feature_idx, best_threshold
    
    def _build_tree(self, X, y, current_depth=0, eps=1e-12):
        """Construit récursivement l'arbre de décision"""
        # Condition d'arrêt
        if np.all(y == y[0]) or current_depth == self.max_depth:
            node = Node()
            node.value = self._calculate_leaf_value(y)
            return node
        
        gain, feature_idx, threshold = self._get_best_split(X, y)
        
        if gain <= eps:
            node = Node()
            node.value = self._calculate_leaf_value(y)
            return node
        
        X_column = X[:, feature_idx]
        left, right = self._split(X_column, threshold)
        X_left, y_left = X[left], y[left]
        X_right, y_right = X[right], y[right]
        
        node = Node()
        node.feature = feature_idx
        node.threshold = threshold
        node.left = self._build_tree(X_left, y_left, current_depth + 1)
        node.right = self._build_tree(X_right, y_right, current_depth + 1)
        return node
        
    def fit(self, X, y):
        """Construit l'arbre de décision à partir des données d'entraînement"""
        self.root = self._build_tree(X, y)
        
    def _traverse_tree(self, x, node):
        """Renvoie la prédiction pour un échantillon donné en parcourant l'arbre"""
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)
    
    def predict(self, X):
        """Renvoie les prédictions pour un ensemble de données"""
        return np.array([self._traverse_tree(x, self.root) for x in X])
        
        
class DecisionTreeClassifier(BaseDecisionTree):
    def _compute_split_gains(self, y_sorted):
        """Renvoie un tableau de taille n - 1 : gain[i] correspond à la coupure entre i et i + 1.
        Utilise la formule de l'impureté de Gini optimisée pour éviter les boucles."""
        n = len(y_sorted)
        classes, y_idx = np.unique(y_sorted, return_inverse=True)
        one_hot = np.zeros((n, len(classes)))
        one_hot[np.arange(n), y_idx] = 1
        one_hot_centered = one_hot - one_hot.mean(axis=0)
        sum_left = np.cumsum(one_hot_centered, axis=0)[:-1]
        n_left = np.arange(1, n)
        n_right = n - n_left
        return np.sum(sum_left ** 2, axis=1)/(n_left * n_right)
        
    def _calculate_leaf_value(self, y):
        """La classe majoritaire pour la classification"""
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]


class DecisionTreeRegressor(BaseDecisionTree):
    def _compute_split_gains(self, y_sorted):
        """Renvoie un tableau de taille n - 1 : gain[i] correspond à la coupure entre i et i + 1.
        Utilise la formule de l'impureté de variance optimisée pour éviter les boucles."""
        n = len(y_sorted)
        y_centered = y_sorted - np.mean(y_sorted)
        sum_left = np.cumsum(y_centered)[:-1]
        n_left = np.arange(1,n)
        n_right = n - n_left
        return (sum_left ** 2)/(n_left * n_right)
        
    def _calculate_leaf_value(self, y):
        """La moyenne des cibles pour la régression"""
        return np.mean(y)
