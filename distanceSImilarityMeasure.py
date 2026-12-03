import numpy as np

x=np.array([2,4,6,8,10])
y=np.array([1,3,5,7,9])

euclidean=np.sqrt(np.sum((x-y)**2))
manhattan=np.sum(np.abs(x-y))
cosine=np.sum(x*y)/(np.sqrt(np.sum(x**2)) * np.sqrt(np.sum(y**2)))

meanX=np.mean(x)
meanY=np.mean(y)

pearson=np.sum((x-meanX)*(y-meanY))/(np.sqrt(np.sum((x-meanX)**2))*np.sqrt(np.sum((y-meanY)**2)))

np_e=np.linalg.norm(x-y)
np_m=np.linalg.norm(x-y,1)
np_c=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
np_p=np.corrcoef(x,y)[0,1]

print(euclidean,np_e)
print(manhattan,np_m)
print(cosine,np_c)
print(pearson,np_p)