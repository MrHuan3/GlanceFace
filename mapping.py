persona_list = ['I', 'E', 'S', 'N', 'F', 'T', 'J', 'P']

mbti2idx = {
    'ISTJ': 0, 'ESTJ': 1, 'ISFJ': 2, 'ESFJ': 3, 
    'ISFP': 4, 'ESFP': 5, 'ISTP': 6, 'ESTP': 7, 
    'INFJ': 8, 'ENFJ': 9, 'INFP': 10, 'ENFP': 11, 
    'INTP': 12, 'ENTP': 13, 'INTJ': 14, 'ENTJ': 15
}

idx2mbti = {
    0: 'ISTJ', 1: 'ESTJ', 2: 'ISFJ', 3: 'ESFJ', 
    4: 'ISFP', 5: 'ESFP', 6: 'ISTP', 7: 'ESTP', 
    8: 'INFJ', 9: 'ENFJ', 10: 'INFP', 11: 'ENFP', 
    12: 'INTP', 13: 'ENTP', 14: 'INTJ', 15: 'ENTJ'
}

ie2idx = {'I': 0, 'E': 1}
sn2idx = {'S': 0, 'N': 1}
ft2idx = {'F': 0, 'T': 1}
jp2idx = {'J': 0, 'P': 1}

idx2ie = {0: 'I', 1: 'E'}
idx2sn = {0: 'S', 1: 'N'}
idx2ft = {0: 'F', 1: 'T'}
idx2jp = {0: 'J', 1: 'P'}
