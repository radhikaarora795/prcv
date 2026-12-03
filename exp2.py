
import numpy as np

def euclidean(x, y):
    return np.sqrt(np.sum((x - y) ** 2))

def manhattan(x, y):
    return np.sum(np.abs(x - y))

def cosine_similarity(x, y):
    return np.dot(x, y) / (np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2)))

def pearson(x, y):
    xm, ym = x - x.mean(), y - y.mean()
    return np.sum(xm * ym) / (np.sqrt(np.sum(xm ** 2)) * np.sqrt(np.sum(ym ** 2)))

x = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
y = np.array([1.0, 3.0, 2.0, 7.0, 9.0])
z = 2 * x   # scaled copy of x

print('--- x vs y ---')
print('Euclidean :', euclidean(x, y), '| numpy:', np.linalg.norm(x - y))
print('Manhattan :', manhattan(x, y), '| numpy:', np.linalg.norm(x - y, 1))
print('Cosine    :', cosine_similarity(x, y))
print('Pearson   :', pearson(x, y), '| numpy:', np.corrcoef(x, y)[0, 1])

print('--- x vs z (z = 2x) ---')
print('Euclidean :', euclidean(x, z))
print('Manhattan :', manhattan(x, z))
print('Cosine    :', cosine_similarity(x, z))
print('Pearson   :', pearson(x, z))
