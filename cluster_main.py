import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import  silhouette_samples, silhouette_score
import json
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse

# url = "https://raw.githubusercontent.com/Mirlaa/Clusterizacao-dados-sem-rotulo/main/Dados/dados_mkt.csv"

# current_data = pd.read_csv(url)

# print(current_data.head())
# print(current_data.info())
# print(current_data["sexo"].unique())

def get_infos():
    url = "https://raw.githubusercontent.com/Mirlaa/Clusterizacao-dados-sem-rotulo/main/Dados/dados_mkt.csv"
    current_data = pd.read_csv(url)
    
    encoder = OneHotEncoder(categories=[['F', 'M', 'NE']], sparse_output=False)
    encoded_sexo = encoder.fit_transform(current_data[["sexo"]])
    encoded_sex_df = pd.DataFrame(encoded_sexo, columns=encoder.get_feature_names_out(["sexo"]))

    final_data = pd.concat([current_data, encoded_sex_df], axis=1).drop('sexo', axis=1)
    kmeans = KMeans(n_clusters=2, random_state=45)
    
    return final_data, kmeans

print("enel echega aqui?")

def new_scale_data():
    final_data, _ = get_infos()
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(final_data)
    final_data_scaled = pd.DataFrame(scaled_data, columns=final_data.columns)
    kmeans = KMeans(n_clusters=3, random_state=45, n_init='auto')
    
    return final_data_scaled, kmeans, scaler


def get_describe(final_data):
    desc = final_data.describe()
    print(f"Qualidade baixa dos dados(scala de dados esta ruim kmeans):\n{desc}")

def get_scale_data(final_data):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(final_data)
    final_data_scaled = pd.DataFrame(scaled_data, columns=final_data.columns)
    
    
    print(f"nova scala de dados com kmeans com limpeza: \n{final_data_scaled.describe()}")

def graf_silhueta(n_clusters, data): 
    kmeans = KMeans(n_clusters=n_clusters, random_state=45, n_init='auto')
    cluster_previous = kmeans.fit_predict(data)

    #calcular silhueta no score medio
    silhueta_media = silhouette_score(data, cluster_previous)
    print(f'Para n_clusters = {n_clusters}, a silhueta média é de {silhueta_media}')
    
    #calcular a pontuacao da silhueta para cada amostra
    silhuete_amostra = silhouette_samples(data, cluster_previous)
    
    #configuracao da figura
    fig, ax1 =plt.subplots(1,1)
    fig.set_size_inches(9,7)
    
    #limite de grafico de silhueta 
    ax1.set_xlim([-0.1, 1])
    ax1.set_ylim([0, len(data) + (n_clusters + 1) * 10])
    
    y_lower = 10
    for i in range(n_clusters):
        ith_cluster_silhuete_amostra = silhuete_amostra[cluster_previous == i]
        ith_cluster_silhuete_amostra.sort()
        
        tamanho_cluster_i = ith_cluster_silhuete_amostra.shape[0]
        
        y_lower = y_lower + tamanho_cluster_i
        
        cor = cm.nipy_spectral(float(i) / n_clusters)     
        ax1.fill_betweenx(np.arange(y_lower - tamanho_cluster_i, y_lower),
                          0,
                          ith_cluster_silhuete_amostra,
                          facecolor=cor,
                          edgecolor=cor,
                          alpha=0.7)    
        ax1.text(-0.05, y_lower - 0.5 * tamanho_cluster_i, str(i))
    
    ax1.axvline(x=silhueta_media, color="red", linestyle="--")
    ax1.set_title(f"Gráfico de Silhueta para {n_clusters} clusters")
    ax1.set_xlabel("Valores do coeficiente de Silhueta")
    ax1.set_ylabel("Cluster")
    ax1.set_yticks([])
    ax1.set_xticks([i/10.0 for i in range(-1, 11)])
    plt.show()
    
# ## como visualizar silhuetas  

def avaliacao(dados):
    resp = {}
    inercia = []
    
    for k in range(2,21):
        kmeans = KMeans(n_clusters=k, random_state=45)
        kmeans.fit(dados)
        inercia.append(kmeans.inertia_)
        resp[f"cluster:{k}"] = {
            "inercia": kmeans.inertia_,
            "silhueta": silhouette_score(dados, kmeans.predict(dados))
        }
    
    return json.loads(json.dumps(resp, indent=2)), inercia


def plot_inercia(inercia):
    plt.figure(figsize=(8, 6))
    plt.plot(range(2, 21), inercia, 'bo-')
    plt.xlabel("Número de Clusters")
    plt.ylabel("Inércia")
    plt.title("Inércia para diferentes quantidades de clusters")
    plt.show()
    
## objetivo é analisar as características dos clusters formados
##encontrar as características mais relevantes de cada cluster

## nesse exemplo foi usada o scaler.reverse_transform para retornar os dados a sua escalda orginal
## porque:  A média “compactada” é matemática, A média revertida é interpretável
## então para um contexto de analise e interpretacao de tendencia e mercado, utilizar a escala original faz mais sentido
def analysis_cluster():
    datas, kmeans, scaler = new_scale_data()
    kmeans.fit_transform(datas)
    datas_analys = pd.DataFrame()
    
    datas_analys[datas.columns] = scaler.inverse_transform(datas)
    
    datas_analys['cluster'] = kmeans.labels_
    
    cluster_media = datas_analys.groupby('cluster').mean()
    # print(cluster_media.T)
    
    cluster_media = cluster_media.transpose()
    cluster_media.columns = [0,1,2]
    # print(cluster_media)
    
    print(cluster_media[0].sort_values(ascending=False))


    

##grupos de interesses(clusters)
##metrics de avaliação de clusterização
##inércia, quanto maior a inercia, mais distante os pontos em relacao do centoide, quanto menor, mais proximos ( menor == mais agrupado)

##Exemplos: models.inertia_ (valor resultado mostrara o quanto distante ou nao esta do nosso centroide)
##Inércia: 24912957.594588578 (distante demais os grupos em relacao ao centroide)
# print("Inércia:", models.inertia_)
    
##valores de silhueta é entre 1 a -1, quanto menor o valor, pior o ponto no  clusterização, ela retorna o valor e separacao e coesao no cluster
##ele retorna valor para cada ponto no cluster
## 1 = bom, 0 = neutro, -1 = ruim em relacao ao cluster
##silhueta

### Inércia: 24912957.594588578
###Silhueta: 0.37997158863020164
##Com base nesse resultado de inercia e silhueta, podemos concluir que a quantidade de clusters pode nao ser o ideal para o agrupamento dos dados


parser = argparse.ArgumentParser(description='Avaliação de Clusterização')
parser.add_argument('--plot_inercia', action='store_true', help='Plotar gráfico de inércia')
parser.add_argument('--graf_silhueta', action='store_true', help='Plotar gráfico de silhueta para o melhor número de clusters')
parser.add_argument('--avaliacao', action='store_true', help='Exibir o melhor número de clusters, inercia e silhueta')
parser.add_argument('--describe', action='store_true', help='Exibir descrição dos dados')
parser.add_argument("--get_scale_data", action="store_true", help="Obter dados escalonados")
parser.add_argument('--avaliacao_nova', action='store_true', help='Avaliar com nova escala de dados')
parser.add_argument('--analysis_cluster', action='store_true', help='Análise detalhada dos clusters')

args = parser.parse_args()

if args.analysis_cluster:
    analysis_cluster()
    
if args.avaliacao_nova:
    final_data,_= new_scale_data()
    
    result, inercia = avaliacao(final_data)
    print(f"quantidade de resultados: { result}")
    best_cluster = min(result.items(), key=lambda x: x[1]['silhueta'])
    
    print(f"Melhor quantidade de clusters (nova escala): {best_cluster[0]} com silhueta de: {best_cluster[1]['silhueta']}")
    print(f"Inércia correspondente (nova escala): {best_cluster[1]['inercia']}")

if args.describe:
    final_data, kmeans = get_infos()
    a = get_describe(final_data)
    print(a)
    
if args.get_scale_data:
    final_data, _ = get_infos()
    b= get_scale_data(final_data)
    print(b)

if args.plot_inercia:
    final_data, _ = get_infos()
    _, inercia = avaliacao(final_data)
    plot_inercia(inercia)

if args.graf_silhueta:
    final_data, _ = get_infos()
    graf_silhueta(2, final_data)
    
if args.avaliacao:
    final_data, _ = get_infos()
    
    result, inercia = avaliacao(final_data)
    best_cluster = min(result.items(), key=lambda x: x[1]['silhueta'])
    
    print(f"Melhor quantidade de clusters: {best_cluster[0]} com silhueta de: {best_cluster[1]['silhueta']}")
    print(f"Inércia correspondente: {best_cluster[1]['inercia']}")
    