import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.cluster import KMeans


st.title("Clusterização de Dados para Marketing")
st.write("""
         Neste projeto, aplicamos o algoritmo de clusterização K-means para identificar e prever agrupamentos de interesses de usuários, com o objetivo de direcionar campanhas de marketing de forma mais eficaz.
         Através dessa análise, conseguimos segmentar o público em bolhas de interesse, permitindo a criação de campanhas personalizadas e mais assertivas, com base nos padrões de comportamento e preferências de cada grupo.
         """)

up_file = st.file_uploader("Faça upload do arquivo CSV com os dados de marketing", type=["csv"])

def processing_prever(df):
     scaler = MinMaxScaler()
     
     encoder = OneHotEncoder(categories=[['F', 'M', 'NE']], sparse_output=False)
     encoded_sexo = encoder.fit_transform(df[["sexo"]])
     encoded_sex_df = pd.DataFrame(encoded_sexo, columns=encoder.get_feature_names_out(["sexo"]))
     
     final_data = pd.concat([df, encoded_sex_df], axis=1).drop('sexo', axis=1)
     
     scaled_data = scaler.fit_transform(final_data)
     final_data_scaled = pd.DataFrame(scaled_data, columns=final_data.columns)
     kmeans = KMeans(n_clusters=2, random_state=45)
     cluster = kmeans.fit_predict(final_data_scaled)
     
     return cluster

if up_file is not None:

    st.write("""
                ### Descrição dos Grupos:
                - **Grupo 0** é focado em um público jovem com forte interesse em moda, música e aparência.
                - **Grupo 1** está muito associado a esportes, especialmente futebol americano, basquete e atividades culturais como banda e rock.
                - **Grupo 2** é mais equilibrado, com interesses em música, dança, e moda.
             """)
    
    df = pd.read_csv(up_file)
    df.insert(0, 'grupos', processing_prever(df))
    
    st.write("### Dados com Grupos Previstos:")
    st.write(df.head(10))
    
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download dos Dados com Grupos Previstos em CSV",
        data=csv,
        file_name='dados_com_grupos.csv',
        mime='text/csv',
    )