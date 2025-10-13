# Building model
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_max_pool as gmp, global_add_pool as gap,global_mean_pool as gep,global_sort_pool
from torch_geometric.utils import dropout_adj
from torch.optim.lr_scheduler import MultiStepLR

'''
Graph Convolutional Network
'''

class GCNN(nn.Module):
    def __init__(self, n_output=1, num_features_pro= 1024, output_dim=128, dropout=0.2, num_layers=3):
        super(GCNN, self).__init__()

        print('GCNN Loaded')

        self.num_layers = num_layers
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_output = n_output 

        # for protein 1 update 
        self.pro1_convs = nn.ModuleList()
        self.pro1_bns = nn.ModuleList()
        for i in range(num_layers):
            in_channels = num_features_pro if i == 0 else output_dim
            self.pro1_convs.append(GCNConv(in_channels, output_dim))
            self.pro1_bns.append(nn.BatchNorm1d(output_dim))

        # for protein 2 update 
        self.pro2_convs = nn.ModuleList()
        self.pro2_bns = nn.ModuleList()
        for i in range(num_layers):
            in_channels = num_features_pro if i == 0 else output_dim
            self.pro2_convs.append(GCNConv(in_channels, output_dim))
            self.pro2_bns.append(nn.BatchNorm1d(output_dim))


        self.relu = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()

        # combined layers update 
        self.fc1 = nn.Linear(2 * output_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256 ,64)
        self.bn2 = nn.BatchNorm1d(64)
        self.out = nn.Linear(64, n_output)


    def forward(self, pro1_data, pro2_data):

        pro1_x = pro1_data.x.float()
        pro1_edge_index = pro1_data.edge_index
        pro1_batch = pro1_data.batch

        # update 
        for i in range(self.num_layers):
            x = self.pro1_convs[i](pro1_x, pro1_edge_index)
            x = self.pro1_bns[i](x)
            x = self.relu(x)
            x = self.dropout(x)

        # global pooling
        x = gep(x, pro1_batch)

        # protein 2
        pro2_x = pro2_data.x.float()
        pro2_edge_index = pro2_data.edge_index
        pro2_batch = pro2_data.batch

        # update 
        for i in range(self.num_layers):
            xt = self.pro2_convs[i](pro2_x, pro2_edge_index)
            xt = self.pro2.bns[i](xt)
            xt = self.relu(xt)
            xt = self.dropout(xt)

        # global pooling
        xt = gep(xt, pro2_batch)

        # concat
        xc = torch.cat((x, xt), 1)

        # dense layers 
        xc = self.fc1(xc)
        xc = self.bn1(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)

        xc = self.fc2(xc)
        xc = self.bn2(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)

        # output layer
        out = self.out(xc)
        out = self.sigmoid(out)
        return out
        
net = GCNN()
print(net)


'''
Graph Attention Network 
'''

class AttGNN(nn.Module):
    def __init__(self, n_output=1, num_features_pro=1024, output_dim=128, dropout=0.2, num_layers=3, heads=1):
        super(AttGNN, self).__init__()
        print('AttGNN Loaded')

        self.num_layers = num_layers
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_output = n_output
        self.hidden_dim = output_dim // heads
        self.heads = heads

        # Protein 1 layers
        self.pro1_convs = nn.ModuleList()
        self.pro1_bns = nn.ModuleList()
        for i in range(num_layers):
            in_channels = num_features_pro if i == 0 else output_dim
            self.pro1_convs.append(
                GATConv(in_channels, self.hidden_dim, 
                       heads=heads, 
                       dropout=dropout,
                       concat=True if i < num_layers - 1 else False)
            )
            # Fix: Use the correct output dimension based on concatenation
            bn_out_dim = output_dim if (i < num_layers - 1 or heads == 1) else output_dim * heads
            self.pro1_bns.append(nn.BatchNorm1d(bn_out_dim))

        # Protein 2 layers
        self.pro2_convs = nn.ModuleList()
        self.pro2_bns = nn.ModuleList()
        for i in range(num_layers):
            in_channels = num_features_pro if i == 0 else output_dim
            self.pro2_convs.append(
                GATConv(in_channels, self.hidden_dim,
                       heads=heads,
                       dropout=dropout,
                       concat=True if i < num_layers - 1 else False)
            )
            # Fix: Same as above for protein 2
            bn_out_dim = output_dim if (i < num_layers - 1 or heads == 1) else output_dim * heads
            self.pro2_bns.append(nn.BatchNorm1d(bn_out_dim))

        self.relu = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()

        # Combined layers
        self.fc1 = nn.Linear(2 * output_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.out = nn.Linear(64, n_output)

    def forward(self, pro1_data, pro2_data):
        # Process protein 1
        x = pro1_data.x.float()
        edge_index = pro1_data.edge_index
        batch = pro1_data.batch
        
        for i in range(self.num_layers):
            x = self.pro1_convs[i](x, edge_index)
            x = self.pro1_bns[i](x)  # Fixed: Changed from pro1.bns to pro1_bns
            x = self.relu(x)
            x = self.dropout(x)
        
        x = gep(x, batch)  # Global pooling

        # Process protein 2
        xt = pro2_data.x.float()
        edge_index_t = pro2_data.edge_index
        batch_t = pro2_data.batch
        
        for i in range(self.num_layers):
            xt = self.pro2_convs[i](xt, edge_index_t)
            xt = self.pro2_bns[i](xt)  # Fixed: Changed from pro2.bns to pro2_bns
            xt = self.relu(xt)
            xt = self.dropout(xt)
            
        xt = gep(xt, batch_t)  # Global pooling

        # Combine features
        xc = torch.cat((x, xt), 1)
        
        # Final layers
        xc = self.fc1(xc)
        xc = self.bn1(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        
        xc = self.fc2(xc)
        xc = self.bn2(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        
        out = self.out(xc)
        return self.sigmoid(out)

net_GAT = AttGNN()
print(net_GAT)

