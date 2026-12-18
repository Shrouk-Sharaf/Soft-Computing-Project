import numpy as np

def triangle(x, a, b, c):
    # height 0 at a, 1 at b, 0 at c; straight lines between; 0 outside [a, c]
    return np.interp(x, [a, b, c], [0, 1, 0], left=0, right=0)

class FuzzyLayer:
    def fit(self, X):
        """Learn the triangles from the TRAINING data only."""
        self.terms = []
        for j in range(X.shape[1]):                      # one feature (column) at a time
            p5, p95 = np.percentile(X[:, j], [5, 95])    # normal range of this feature
            mid = (p5 + p95) / 2                         # centre of the range
            h = (p95 - p5) / 2                           # distance between peaks

            low    = (p5 - h, p5,  mid)                  # peak at p5
            medium = (p5,     mid, p95)                  # peak at mid
            high   = (mid,    p95, p95 + h)              # peak at p95
            self.terms.append((p5, p95, low, medium, high))
        return self

    def transform(self, X):
        """Turn raw features into membership degrees (low, medium, high per feature)."""
        columns = []
        for j, (p5, p95, low, medium, high) in enumerate(self.terms):
            x = np.clip(X[:, j], p5, p95)                # extreme values count as fully low/high
            columns.append(triangle(x, *low))
            columns.append(triangle(x, *medium))
            columns.append(triangle(x, *high))
        return np.column_stack(columns)                  # tranformed features !