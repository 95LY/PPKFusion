#coding=utf-8
import pdb
import os
import csv
import codecs
import numpy as np
import networkx as nx
import pickle
import torch
import time
import timeit

from rdkit import Chem
from rdkit.Chem import AllChem
from typing import List, Tuple, Union
from torch_geometric.utils import from_networkx, tree_decomposition
import torch.nn.functional as F
from pysmiles import read_smiles
import openbabel as ob

import argparse
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem import MACCSkeys

parser = argparse.ArgumentParser()

parser.add_argument('--ori_dataset_path', type=str, default="../datasets/moleculenet/") ### Directory of original data (csv files)
parser.add_argument('--dataset', type=str, default="bace")
parser.add_argument('--pro_dataset_path', type=str, default="../datasets/moleculenet_pro/") ### Directory to save the processed data.
parser.add_argument('--graph_level_feature', type=bool, default=True) ### use graph-level feature (RDKit 2D Features (Normalized)) or not.
parser.add_argument('--junction_tree', type=bool, default=True) ### generate junction tree (subgraph) or note

args = parser.parse_args()

print("=====Hyperparameter configuration=====")
print(args)
print("======================================")

### Adaptively adjust from https://github.com/chemprop/chemprop

BOND_FDIM = 14 # 键特征的维度(每个键有14个特征)

MAX_ATOMIC_NUM = 100 # 最大原子序数
# 包含多个键值对的字典，定义了不同原子特征的可能取值
ATOM_FEATURES = {
    'atomic_num': list(range(MAX_ATOMIC_NUM)), # 原子序数0-99
    'degree': [0, 1, 2, 3, 4, 5], # 原子的度0-5
    'formal_charge': [-1, -2, 1, 2, 0], # 原子的正负电荷
    'chiral_tag': [0, 1, 2, 3], # 原子的立体化学信息
    'num_Hs': [0, 1, 2, 3, 4], #氢原子的数量0-4
    # 原子的杂化方式
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],
}

# Distance feature sizes
PATH_DISTANCE_BINS = list(range(10))
THREE_D_DISTANCE_MAX = 20
THREE_D_DISTANCE_STEP = 1
THREE_D_DISTANCE_BINS = list(range(0, THREE_D_DISTANCE_MAX + 1, THREE_D_DISTANCE_STEP))

with open('../funcgroup.txt', "r") as f:
    funcgroups = f.read().strip().split('\n')
    name = [i.split()[0] for i in funcgroups]
    smart = [Chem.MolFromSmarts(i.split()[1]) for i in funcgroups]
    smart2name = dict(zip(smart, name))

def onek_encoding_unk(value: int, choices: List[int]) -> List[int]:
    """
    Creates a one-hot encoding.
    :param value: The value for which the encoding should be one.
    :param choices: A list of possible values.
    :return: A one-hot encoding of the value in a list of length len(choices) + 1.
    If value is not in the list of choices, then the final element in the encoding is 1.
    """
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1

    return encoding


def atom_features(atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for an atom.
    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num']) + \
               onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree']) + \
               onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge']) + \
               onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES['chiral_tag']) + \
               onek_encoding_unk(int(atom.GetTotalNumHs()), ATOM_FEATURES['num_Hs']) + \
               onek_encoding_unk(int(atom.GetHybridization()), ATOM_FEATURES['hybridization']) + \
               [1 if atom.GetIsAromatic() else 0] + \
               [atom.GetMass() * 0.01]  # scaled to about the same range as other features

    # print(len(onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num'])))
    # print(len(onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree'])))
    # print(len(onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge'])))
    # print(len(onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES['chiral_tag'])))
    # print(len(onek_encoding_unk(int(atom.GetTotalNumHs()), ATOM_FEATURES['num_Hs'])))
    # print(len(onek_encoding_unk(int(atom.GetHybridization()), ATOM_FEATURES['hybridization'])))
    # print(len([1 if atom.GetIsAromatic() else 0]))
    # print(len([atom.GetMass() * 0.01]))

    if functional_groups is not None:
        features += functional_groups
    return features


def bond_features(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for a bond.
    :param bond: A RDKit bond.
    :return: A list containing the bond features.
    """
    if bond is None:
        fbond = [1] + [0] * (BOND_FDIM - 1)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0)
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))


    return fbond

def maccskeys_emb(mol):
    return list(MACCSkeys.GenMACCSKeys(mol))

fdefName = os.path.join(RDConfig.RDDataDir,'BaseFeatures.fdef')
factory = ChemicalFeatures.BuildFeatureFactory(fdefName)

def pharm_property_types_feats(mol,factory=factory):
    types = [i.split('.')[1] for i in factory.GetFeatureDefs().keys()]
    feats = [i.GetType() for i in factory.GetFeaturesForMol(mol)]
    result = [0] * len(types)
    for i in range(len(types)):
        if types[i] in list(set(feats)):
            result[i] = 1
    return result

def match_fg(mol, coordinates):
    functional_group_list = []
    functional_group_mol_list = []
    functional_group_mol_object_list = []
    functional_group_feature_list = []
    functional_group_coordinates = []
    for sm in smart:
        match_indices = mol.GetSubstructMatch(sm)
        if match_indices:
            # print(f"Functional Group {smart2name[sm]} found at indices: {match_indices}")

            # Create a new molecule from the matching atoms
            matched_mol = Chem.MolFragmentToSmiles(mol, match_indices)
            functional_group_mol_list.append(matched_mol)
            matched_mol = Chem.MolFromSmiles(matched_mol)
            functional_group_mol_object_list.append(matched_mol)

            emb_0 = maccskeys_emb(matched_mol)
            emb_1 = pharm_property_types_feats(matched_mol)
            emb = emb_0 + emb_1
            functional_group_feature_list.append(emb)

            # Get and print atom types for each match
            atom_types = [mol.GetAtomWithIdx(atom_idx).GetSymbol() for atom_idx in match_indices]
            # print(f"  Atom Types: {atom_types}")

            all_atom_coordinates_list = []

            for index in match_indices:
                atom_coordinates = coordinates[index]
                all_atom_coordinates_list.append(atom_coordinates)
                # print(f"  Atom ID: {index}")
                # print(f"  Atom Coordinates: {atom_coordinates}")

            # print(all_atom_coordinates_list)
            # 使用 zip 函数将列表转置
            transposed_coordinates = list(zip(*all_atom_coordinates_list))

            # 计算每列的平均值
            averages = [sum(column) / len(column) for column in transposed_coordinates]

            # 打印结果
            # print("Functional Group Coordinates:", averages)
            functional_group_coordinates.append(averages)

            functional_group_list.append(smart2name[sm])
    # print("All_Functional_Group_Coordinates", functional_group_coordinates)
    return functional_group_list, functional_group_mol_list, functional_group_mol_object_list, functional_group_feature_list, functional_group_coordinates

def detection_fg(mol):
    functional_group_list = []

    for sm in smart:
        match_indices = mol.GetSubstructMatch(sm)
        if match_indices:
            functional_group_list.append(smart2name[sm])
    return functional_group_list

from descriptastorus.descriptors import rdNormalizedDescriptors
import scipy.stats


# 从给定的分子中提取2D规范化特征(图级特征)
def rdkit_2d_normalized_features_generator(mol):
    smiles = Chem.MolToSmiles(mol, isomericSmiles=True) if type(mol) != str else mol # mol对象——>smiles
    generator = rdNormalizedDescriptors.RDKit2DNormalized() # 特征生成器,为SMILES生成2D规范化特征
    features = generator.process(smiles)[1:]

    return features

def custom_get_coordinates(mol):
    # 将 RDKit 分子转换为 Open Babel 分子
    obmol = ob.OBMol()
    obconversion = ob.OBConversion()
    obconversion.SetInFormat("sdf")  # 设置输入格式为 SDF
    obconversion.SetOutFormat("mol2")  # 设置输出格式为 MOL2
    obconversion.ReadString(obmol, Chem.MolToMolBlock(mol))

    # 创建 UFF 力场
    ff = ob.OBForceField.FindForceField("UFF")

    # 设置力场
    ff.Setup(obmol)

    # 生成 3D 坐标
    ff.GetCoordinates(obmol)

    # 存储坐标的列表
    coordinates_list = []

    # 迭代原子并将坐标添加到列表
    for atom in ob.OBMolAtomIter(obmol):
        coordinates_list.append((atom.GetX(), atom.GetY(), atom.GetZ()))

    return coordinates_list

def smile_to_graph(smile):
    print(smile)

    mol = Chem.MolFromSmiles(smile)
    if mol is not None:
        Chem.AddHs(mol)
        try:
            # 使用 timeit 模块测量执行时间
            elapsed_time = timeit.timeit(lambda: AllChem.EmbedMolecule(mol, AllChem.ETKDG()), number=1)

            # 如果执行时间超过1分钟，执行自定义代码
            if elapsed_time > 60:  # 60秒 = 1分钟
                print("获取构象时间超时！")
                coordinates = custom_get_coordinates()
            else:
                # Embed molecule using ETKDG
                AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                coords = mol.GetConformer(0).GetPositions()
                mol = Chem.RemoveHs(mol, sanitize=False)
                coordinates = [(x, y, z) for (x, y, z) in coords]
        except ValueError:
            try:
                # 移除之前的构象
                mol.RemoveAllConformers()
                # 使用 timeit 模块测量执行时间
                elapsed_time = timeit.timeit(lambda: AllChem.UFFOptimizeMolecule(mol), number=1)

                # 如果执行时间超过1分钟，执行自定义代码
                if elapsed_time > 60:  # 60秒 = 1分钟
                    print("获取构象时间超时！")
                    coordinates = custom_get_coordinates()
                else:
                    # Embed molecule using ETKDG
                    AllChem.UFFOptimizeMolecule(mol)
                    coords = mol.GetConformer(0).GetPositions()
                    mol = Chem.RemoveHs(mol, sanitize=False)
                    coordinates = [(x, y, z) for (x, y, z) in coords]
            except ValueError:
                # print(smile)
                # print("All optimization methods failed. Molecule does not have valid conformers.")
                coordinates = custom_get_coordinates(mol)

    atoms = [atom_features(atom) for atom in mol.GetAtoms()] # 创建一个包含分子中所有原子特征的列表
    """
    print(len(atoms))
    for atom in mol.GetAtoms():
        print(atom.GetSymbol())
    """

    if args.graph_level_feature:
        graph_feature = rdkit_2d_normalized_features_generator(smile) # 生成分子的图级特征
        G = nx.Graph(graph_attr=graph_feature) # 创建一个空的图对象G，并将图级特征存储在图的属性中

    else:
        G = nx.Graph()

    G.graph['tree_edge_index']=1

    # 为图G添加节点和节点特征
    for i in range(len(atoms)): # 遍历每个原子
        # print(i)
        # print(coordinates[0])
        G.add_node(i) # 原子i作为节点i添加到图G中
        G.nodes[i]['x'] = atoms[i] # 节点i的特征x为该原子i的特征
        G.nodes[i]['pos'] = coordinates[i]

    # 为图G添加边和边特征
    for i in range(len(atoms)): # 遍历每对原子
        for j in range(i, len(atoms)):
            bond = mol.GetBondBetweenAtoms(i, j) # 检查原子i和原子j之间是否存在键
            if bond:
                G.add_edge(i, j) # 在图G中节点i和节点j之间创建一条边
                G.edges[i, j]['edge_attr'] = bond_features(bond) # 边i,j的特征edge_attr为该键(i,j)的特征

        G.graph['triple_index'] = subgraph_index(G, 2)
        G.graph['quadra_index'] = subgraph_index(G, 3)

    functional_group_list, functional_group_mol_list, functional_group_mol_object_list, functional_group_feature_list, functional_group_coordinates = match_fg(mol, coordinates)

    if len(functional_group_feature_list) != 0:

        # Convert each sublist to a PyTorch Tensor
        tensor_list = [torch.Tensor(sublist) for sublist in functional_group_feature_list]

        # Convert the list of Tensors to a single PyTorch Tensor
        final_tensor = torch.stack(tensor_list)

        G.graph['functional_feature'] = final_tensor
        G.graph['functional_num'] = len(functional_group_list)

        # Convert each sublist to a PyTorch Tensor
        tensor_list = [torch.Tensor(sublist) for sublist in functional_group_coordinates]

        # Convert the list of Tensors to a single PyTorch Tensor
        final_tensor = torch.stack(tensor_list)

        G.graph['functional_coordinates'] = final_tensor

    else:
        print("分子没有官能团。")

    if args.junction_tree:
        out = tree_decomposition(mol, return_vocab=True) # 树分解算法返回连接树(一个点对应原始分子图中的一个子图)中边的索引、原子到子图的映射、子图的数量和子图的特征
        tree_edge_index, atom2clique_index, num_cliques, x_clique = out
        G.graph['tree_edge_index'] = tree_edge_index
        G.graph['atom2clique_index'] = atom2clique_index
        G.graph['num_cliques'] = num_cliques
        G.graph['x_clique'] = x_clique

    print("==========Finish==========")

    return G # 图G中的节点代表原子，边代表化学键；x代表点的特征、edge_attr代表边的特征、tree_edge_index, atom2clique_index, num_cliques, x_clique代表连接树信息

def smiles_for_graph(smile):
    mol = Chem.MolFromSmiles(smile)

    G = nx.Graph()
    atoms = [atom.GetIdx() for atom in mol.GetAtoms()]

    for i in range(len(atoms)):
        G.add_node(i)

    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        G.add_edge(start, end)

    return G


def get_max_one_hop_neighbors(smiles_list):
    max_degrees = []

    for smiles_string in smiles_list:
        graph = smiles_for_graph(smiles_string)
        degrees = graph.degree()
        max_degree_in_graph = max(dict(degrees).values())
        max_degrees.append(max_degree_in_graph)

    return max_degrees

# 输入数据转化为分子对象(mol对象)
def mol_from_data(data):
    mol = Chem.RWMol()

    x = data.x if data.x.dim() == 1 else data.x[:, 0]
    for z in x.tolist():
        mol.AddAtom(Chem.Atom(z))

    row, col = data.edge_index
    mask = row < col
    row, col = row[mask].tolist(), col[mask].tolist()

    bond_type = data.edge_attr
    bond_type = bond_type if bond_type.dim() == 1 else bond_type[:, 0]
    bond_type = bond_type[mask].tolist()

    for i, j, bond in zip(row, col, bond_type):
        assert bond >= 1 and bond <= 4
        mol.AddBond(i, j, bonds[bond - 1])

    return mol.GetMol()

# 从CSV文件中读取数据并将数据分为两部分：输入（inputs）和标签（labels）
def data_reader(file_name):
    inputs = []
    labels = []
    with codecs.open(file_name, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f) # 使用csv.DictReader创建一个CSV文件的字典读取器，允许按列名称访问数据
        for row in reader: # 循环遍历CSV文件的每一行
            smiles = row['smiles'] # 从当前行中获取名为smiles的列的值

            mol = Chem.MolFromSmiles(smiles)
            functional_group_list = detection_fg(mol)
            if mol is not None:
                Chem.AddHs(mol)
                try:
                    # 使用 timeit 模块测量执行时间
                    elapsed_time = timeit.timeit(lambda: AllChem.EmbedMolecule(mol, AllChem.ETKDG()), number=1)

                    # 如果执行时间超过1分钟，执行自定义代码
                    if elapsed_time > 60:  # 60秒 = 1分钟
                        print("获取构象时间超时！")
                        coordinates = custom_get_coordinates()
                    else:
                        # Embed molecule using ETKDG
                        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                        coords = mol.GetConformer(0).GetPositions()
                        mol = Chem.RemoveHs(mol, sanitize=False)
                        coordinates = [(x, y, z) for (x, y, z) in coords]
                except ValueError:
                    try:
                        # 移除之前的构象
                        mol.RemoveAllConformers()
                        # 使用 timeit 模块测量执行时间
                        elapsed_time = timeit.timeit(lambda: AllChem.UFFOptimizeMolecule(mol), number=1)

                        # 如果执行时间超过1分钟，执行自定义代码
                        if elapsed_time > 60:  # 60秒 = 1分钟
                            print("获取构象时间超时！")
                            coordinates = custom_get_coordinates()
                        else:
                            # Embed molecule using ETKDG
                            AllChem.UFFOptimizeMolecule(mol)
                            coords = mol.GetConformer(0).GetPositions()
                            mol = Chem.RemoveHs(mol, sanitize=False)
                            coordinates = [(x, y, z) for (x, y, z) in coords]
                    except ValueError:
                        print(smiles)
                        print("All optimization methods failed. Molecule does not have valid conformers. Throw the molecules with no conformer generated")
                        # coordinates = custom_get_coordinates(mol)

            if len(coordinates) != 0 and len(functional_group_list) != 0:
                inputs.append(smiles)
                labels.append([float(row[y]) if row[y] != '' else np.nan for y in row.keys() if y != 'smiles' and y != 'id'])
        return inputs, np.array(labels)

def subgraph_index(G, n):

    allpaths = []
    for node in G:
        paths = findPaths(G, node , n)
        allpaths.extend(paths)
    allpaths = torch.tensor(allpaths, dtype=torch.long).T
    return allpaths

def findPaths(G,u,n,excludeSet = None):
    if excludeSet == None:
        excludeSet = set([u])
    else:
        excludeSet.add(u)
    if n==0:
        return [[u]]
    paths = [[u]+path for neighbor in G.neighbors(u) if neighbor not in excludeSet for path in findPaths(G,neighbor,n-1,excludeSet)]
    excludeSet.remove(u)
    return paths

# 将网络数据（表示分子结构的图形）和相应的标签转换为PyTorch Geometric库中的数据对象
def save_to_data(networks, labels):

    num_id = 1

    dataset = []
    for idx, nx in enumerate(networks): # idx是当前网络的索引，nx是一个NetworkX图对象
        num_id = num_id + 1
        data = from_networkx(nx) # from_networkx函数将NetworkX图对象转换为PyTorch Geometric数据对象

        ### data format
        # x: torch.float32
        # edge_index: torch.int64
        # edge_attr: torch.float32
        # y: torch.float32
        # graph_attr: torch.float32
        # tree_edge_index: torch.int64
        # atom2clique_index: torch.int64
        # num_cliques: torch.int64
        # x_clique: torch.int64

        data['y'] = torch.tensor(labels[idx], dtype=torch.float32) # lable
        ### If there is no edge, we should give an empty tensor (size: [0,BOND_FDIM]) to edge_attr
        if data['edge_index'].shape[-1] == 0:
            print("There is no edge, we should give an empty tensor to edge_attr. Molecule is in row:", (idx+2))
            data['edge_attr'] = torch.empty([0, BOND_FDIM])
            # data['one_hop_edge_index'] = torch.empty([0, 6])
            # data['two_hop_edge_index'] = torch.empty([0, 20])

        data['x'] = data['x'].to(dtype=torch.float32) # 节点特征
        data['edge_index'] = data['edge_index'].to(dtype=torch.int64) # 边的连接关系
        data['edge_attr'] = data['edge_attr'].to(dtype=torch.float32) # 边特征
        data['idx'] = torch.tensor(idx, dtype=torch.float32) # 当前网络的索引

        data['pos'] = data['pos']

        data.triple_index = nx.graph['triple_index'].to(dtype=torch.int64)
        data.quadra_index = nx.graph['quadra_index'].to(dtype=torch.int64)

        data.functional_feature = nx.graph['functional_feature'].to(dtype=torch.float32)
        data.functional_coordinates = nx.graph['functional_coordinates'].to(dtype=torch.float32)

        # print(nx.graph['functional_num'])
        data.functional_num = nx.graph['functional_num']

        # data.functional_num = nx.graph['functional_num'].to(dtype=torch.int64)

        # 寻找匹配的列
        matching_columns_1 = []
        matching_columns_2 = []
        print(f"正在把第{num_id}行分子转化为pt数据")
        for i in range(data.triple_index.size(1)):
            edge_2_start = data.triple_index[0][i].item()
            edge_2_end = data.triple_index[1][i].item()
            edge_2_extra = data.triple_index[2][i].item()
            for j in range(data['edge_index'].size(1)):
                if edge_2_start == data['edge_index'][0][j].item() and edge_2_end == data['edge_index'][1][j].item():
                    matching_columns_1.append(j)
                if edge_2_end == data['edge_index'][0][j].item() and edge_2_extra == data['edge_index'][1][j].item():
                    matching_columns_2.append(j)

        one_hop_two_chain_edge_index = torch.tensor([matching_columns_1, matching_columns_2], device='cuda:0')
        data.one_hop_two_chain_edge_index = one_hop_two_chain_edge_index

        # 寻找匹配的列
        matching_columns_3 = []
        matching_columns_4 = []
        matching_columns_5 = []
        print(f"正在把第{num_id}行分子转化为pt数据")
        for i in range(data.quadra_index.size(1)):
            edge_2_start = data.quadra_index[0][i].item()
            edge_2_mid = data.quadra_index[1][i].item()
            edge_2_end = data.quadra_index[2][i].item()
            edge_2_extra = data.quadra_index[3][i].item()

            for j in range(data['edge_index'].size(1)):
                if edge_2_start == data['edge_index'][0][j].item() and edge_2_mid == data['edge_index'][1][j].item():
                    matching_columns_3.append(j)
                if edge_2_mid == data['edge_index'][0][j].item() and edge_2_end == data['edge_index'][1][j].item():
                    matching_columns_4.append(j)
                if edge_2_end == data['edge_index'][0][j].item() and edge_2_extra == data['edge_index'][1][j].item():
                    matching_columns_5.append(j)

        two_hop_three_chain_edge_index = torch.tensor([matching_columns_3, matching_columns_4, matching_columns_5], device='cuda:0')
        data.two_hop_three_chain_edge_index = two_hop_three_chain_edge_index

        if args.graph_level_feature:
            graph_attr = torch.tensor(nx.graph['graph_attr'], dtype=torch.float32) # 图特征
            is_nan = ~(graph_attr == graph_attr)
            graph_attr[is_nan] = 0 ### replace nan with 0
            data.graph_attr = torch.reshape(graph_attr, (1,200))
        if args.junction_tree:
            data.tree_edge_index = nx.graph['tree_edge_index'].to(dtype=torch.int64)
            data.atom2clique_index = nx.graph['atom2clique_index'].to(dtype=torch.int64)
            data.num_cliques = torch.tensor([nx.graph['num_cliques']], dtype=torch.int64)
            data.x_clique = nx.graph['x_clique'].to(dtype=torch.int64)

        dataset.append(data)

    return dataset


smiles, labels = data_reader(args.ori_dataset_path + args.dataset +'.csv')

# # ↓↓↓单独存一下↓↓↓
# print(smiles[0])
# print(labels[0])
# # ↑↑↑单独存一下↑↑↑
#
print("==========正在将smile数据转化为graph数据==========")
networks = [smile_to_graph(smile) for smile in smiles]
print("==========完成将smile数据转化为graph数据==========")

graph_set = save_to_data(networks, labels)

# Create the directory if it does not exist
if not os.path.isdir(args.pro_dataset_path):
	os.makedirs(args.pro_dataset_path)

torch.save(graph_set, args.pro_dataset_path + args.dataset + '.pt')



# # ↓↓↓单独存某个smiles序列↓↓↓
# print("==========正在将单个smile数据转化为graph数据==========")
# # network = [smile_to_graph(smiles[88])]
# network = [smile_to_graph('Clc1cc2nc([nH]c2cc1)N')]
# print("==========完成将单个smile数据转化为graph数据==========")
#
# graph_set = save_to_data(network, labels[0])
#
# # Create the directory if it does not exist
# if not os.path.isdir(args.pro_dataset_path):
# 	os.makedirs(args.pro_dataset_path)
#
# path = 'single_molecular_smiles'
# torch.save(graph_set, args.pro_dataset_path + path + '.pt')
# # ↑↑↑单独存某个smiles序列↑↑↑