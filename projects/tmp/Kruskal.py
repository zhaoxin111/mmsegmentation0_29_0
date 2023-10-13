'''
https://blog.csdn.net/meng_xin_true/article/details/107841696
'''
graph = {
    0: {
        1: 4,
        7: 8
    },
    1: {
        2: 8,
        7: 11
    },
    2: {
        8: 2,
        5: 4,
        3: 7
    },
    3: {
        4: 9,
        5: 14
    },
    4: {
        5: 10
    },
    5: {
        6: 2
    },
    6: {
        7: 1,
        8: 6
    },
    7: {
        8: 7
    },
    8: {}
}


#初始化并查集，使每一个节点单独存在于一个集合中
def init_set(graph):
    set_dic = dict()
    for i, j in zip(range(len(graph)), graph.keys()):
        set_dic[i] = {j}
    return set_dic


#将边及权重以三元组 "（始点，终点，权重）"的形式存放在数列中，
#并按照权重大小进行由低到高排序
def init_distance(graph):
    distance_list = []
    for i in graph.keys():
        for j in graph[i].keys():
            if i != j:
                distance_list.append((i, j, graph[i][j]))
    distance_list.sort(key=lambda x: x[-1], reverse=False)
    return distance_list


set_dic = init_set(graph)
distance_list = init_distance(graph)
choice = []  #以选取边的列表,choice:选择

#判断边的首尾两顶点是否在同一个集合内，若不在，则构不成环，
#将此边放入choice列表中
for edge in distance_list:
    for i in set_dic.keys():
        if edge[0] in set_dic[i]:
            shou = i
        if edge[1] in set_dic[i]:
            wei = i
    if shou != wei:
        set_dic[shou] = set_dic[shou] | set_dic[wei]
        del set_dic[wei]
        choice.append(edge)

print(sum([x[-1] for x in choice]))
for item in choice:
    print(item)
