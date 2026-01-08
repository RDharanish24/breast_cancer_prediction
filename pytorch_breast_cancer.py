import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

data=load_breast_cancer()
x,y=data.data,data.target

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)

scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

x_train=torch.tensor(x_train,dtype=torch.float32).to(device)
x_test=torch.tensor(x_test,dtype=torch.float32).to(device)
y_train=torch.tensor(y_train,dtype=torch.float32).to(device)
y_test=torch.tensor(y_test,dtype=torch.float32).to(device)

class Neuralnet(nn.Module):
  def __init__(self,input_size,hidden_size,output_size):
    super(Neuralnet,self).__init__()
    self.fc1=nn.Linear(input_size,hidden_size)
    self.relu=nn.ReLU()
    self.fc2=nn.Linear(hidden_size,output_size)
    self.sigmoid=nn.Sigmoid()

  def forward(self,x):
    out=self.fc1(x)
    out=self.relu(out)
    out=self.fc2(out)
    out=self.sigmoid(out)
    return out

input_size=x_train.shape[1]
hidden_size=64
output_size=1

learning_rate=0.01
num_epochs=50

model=Neuralnet(input_size,hidden_size,output_size).to(device)

criterion=nn.BCELoss()
optimizer=optim.Adam(model.parameters(),lr=learning_rate)

for epoch in range(num_epochs):
  model.train()
  optimizer.zero_grad()
  outputs=model(x_train)
  loss=criterion(outputs,y_train.unsqueeze(1))
  loss.backward()
  optimizer.step()

  with torch.no_grad():
    predicted=outputs.round()
    correct=(predicted==y_train.unsqueeze(1)).float().sum()
    accuracy=correct/y_train.size(0)

  if (epoch+1)%10==0:
    print(f"epoch[{epoch+1}/{num_epochs}],loss:{loss.item():.4f},accuracy:{accuracy.item():.4f}")

model.eval()
with torch.no_grad():
  outputs=model(x_train)
  predicted=outputs.round()
  correct=(predicted==y_train.unsqueeze(1)).float().sum()
  accuracy=correct/y_train.size(0)

with torch.no_grad():
    predicted=outputs.round()
    correct=(predicted==y_train.unsqueeze(1)).float().sum()
    accuracy=correct/y_train.size(0)

if (epoch+1)%10==0:
    print(f"epoch[{epoch+1}/{num_epochs}],loss:{loss.item():.4f},accuracy:{accuracy.item():.4f}")

model.eval()
with torch.no_grad():
  outputs=model(x_test)
  predicted=outputs.round()
  correct=(predicted==y_test.unsqueeze(1)).float().sum()
  accuracy=correct/y_test.size(0)

with torch.no_grad():
    predicted=outputs.round()
    correct=(predicted==y_test.unsqueeze(1)).float().sum()
    accuracy=correct/y_test.size(0)

if (epoch+1)%10==0:
    print(f"epoch[{epoch+1}/{num_epochs}],loss:{loss.item():.4f},accuracy:{accuracy.item():.4f}")

