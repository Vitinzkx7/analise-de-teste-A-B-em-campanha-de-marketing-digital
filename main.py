import gc  # ── OTIMIZAÇÃO: coleta de lixo explícita
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import scipy.stats as stats
from scipy.stats import norm, ttest_ind, chi2_contingency, f_oneway, pearsonr, spearmanr
from scipy.stats import mannwhitneyu, kruskal, wilcoxon, beta, gamma, binom
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import TTestIndPower

# Scikit-learn imports consolidados
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report,
                             mean_squared_error, mean_absolute_error, r2_score, silhouette_score)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from xgboost import XGBClassifier
from dotenv import load_dotenv
# helper para salvar figuras e liberar memória
def salvar_e_fechar(caminho, dpi=300):
    """Salva a figura atual e fecha TODAS as figuras abertas."""
    plt.savefig(caminho, dpi=dpi, bbox_inches='tight')
    plt.close('all')  # garante que nenhuma figura fique acumulada na memória

# Carregando Variáveis de Ambiente
load_dotenv()

# Conexão do Banco de Dados
DB_HOST = os.getenv("DB_HOST")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")

# Estatística Descritiva

# Carregar os dados
df = pd.read_csv(
    'dados_limpos.csv',
    usecols=['user_id', 'converted', 'total_ads', 'most_ads_hour', 'test_group', 'most_ads_day'],
    dtype={
        'converted': 'int8',
        'total_ads': 'int16',
        'most_ads_hour': 'int8',
        'user_id': 'int32',
        'test_group': 'category',
        'most_ads_day': 'category'
    }
)

# Criar pasta para salvar os gráficos
pasta_estatistica = 'Estatística Descritiva'
if not os.path.exists(pasta_estatistica):
    os.makedirs(pasta_estatistica)

# Configuração de estilo para os gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Informações Gerais do Dataset
print(f"\nShape do dataset: {df.shape}")
print(f"\nColunas: {list(df.columns)}")
print(f"\nTipos de dados:")
print(df.dtypes)
print(f"\nInformações do dataset:")
print(df.info())
print(f"\nPrimeiras 5 linhas:")
print(df.head())
print(f"\nÚltimas 5 linhas:")
print(df.tail())

# Estatísticas Descritivas Básicas

# Estatísticas para variáveis numéricas
print("\n Variáveis Numéricas ")
desc_numericas = df[['converted', 'total_ads', 'most_ads_hour']].describe()
print(desc_numericas)

# Salvar estatísticas numéricas em CSV
desc_numericas.to_csv(os.path.join(pasta_estatistica, 'estatisticas_numericas.csv'))

# Estatísticas para variáveis categóricas
print("\n Variáveis Categóricas ")
print("\nDistribuição do grupo de teste (test_group):")
print(df['test_group'].value_counts())
print("\nDistribuição do grupo de teste (%):")
print(df['test_group'].value_counts(normalize=True) * 100)

print("\nDistribuição da variável converted:")
print(df['converted'].value_counts())
print("\nTaxa de conversão geral: {:.2f}%".format(df['converted'].mean() * 100))

print("\nDistribuição do dia com mais anúncios (most_ads_day):")
print(df['most_ads_day'].value_counts())

# Análise por grupo (psa X Controle)

# Estatísticas por grupo
estatisticas_grupo = df.groupby('test_group').agg({
    'converted': ['count', 'sum', 'mean'],
    'total_ads': ['mean', 'median', 'std', 'min', 'max'],
    'most_ads_hour': ['mean', 'median']
}).round(3)

print("\nEstatísticas por grupo:")
print(estatisticas_grupo)
estatisticas_grupo.to_csv(os.path.join(pasta_estatistica, 'estatisticas_por_grupo.csv'))

# Taxa de conversão por grupo
taxa_conversao_grupo = df.groupby('test_group')['converted'].agg(['count', 'sum', 'mean'])
taxa_conversao_grupo['taxa_percentual'] = taxa_conversao_grupo['mean'] * 100
print("\nTaxa de conversão por grupo:")
print(taxa_conversao_grupo)

# Gráficos de Distribuição

# Distribuição da variável converted (conversão)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Gráfico de barras para conversão
converted_counts = df['converted'].value_counts()
axes[0].bar(['Não Convertido (0)', 'Convertido (1)'], converted_counts.values,
            color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
axes[0].set_title('Distribuição de Conversões', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Conversão')
axes[0].set_ylabel('Número de Usuários')
for i, v in enumerate(converted_counts.values):
    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

# Gráfico de pizza para conversão
cores = ['#FF6B6B', '#4ECDC4']
labels = ['Não Convertido', 'Convertido']
axes[1].pie(converted_counts.values, labels=labels, colors=cores, autopct='%1.1f%%',
            startangle=90, explode=(0.02, 0.02), shadow=True)
axes[1].set_title('Proporção de Conversões', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'distribuicao_conversao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Distribuição do total de anúncios
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Histograma
axes[0, 0].hist(df['total_ads'], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Histograma do Total de Anúncios', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Total de Anúncios')
axes[0, 0].set_ylabel('Frequência')
axes[0, 0].axvline(df['total_ads'].mean(), color='red', linestyle='--', linewidth=2, label=f'Média: {df["total_ads"].mean():.2f}')
axes[0, 0].axvline(df['total_ads'].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df["total_ads"].median():.2f}')
axes[0, 0].legend()

# Boxplot
axes[0, 1].boxplot(df['total_ads'], vert=False, patch_artist=True, boxprops=dict(facecolor='#3498db'))
axes[0, 1].set_title('Boxplot do Total de Anúncios', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Total de Anúncios')

# Densidade
df['total_ads'].plot(kind='kde', ax=axes[1, 0], color='#3498db', linewidth=2)
axes[1, 0].set_title('Distribuição de Densidade - Total de Anúncios', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Total de Anúncios')
axes[1, 0].set_ylabel('Densidade')
axes[1, 0].axvline(df['total_ads'].mean(), color='red', linestyle='--', linewidth=2, label=f'Média: {df["total_ads"].mean():.2f}')
axes[1, 0].axvline(df['total_ads'].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df["total_ads"].median():.2f}')
axes[1, 0].legend()

# Estatísticas em texto
estatisticas_texto = f"""
Estatísticas do Total de Anúncios:
Média: {df['total_ads'].mean():.2f}
Mediana: {df['total_ads'].median():.2f}
Moda: {df['total_ads'].mode().values[0]}
Desvio Padrão: {df['total_ads'].std():.2f}
Variância: {df['total_ads'].var():.2f}
Mínimo: {df['total_ads'].min()}
Máximo: {df['total_ads'].max()}
Amplitude: {df['total_ads'].max() - df['total_ads'].min()}
1º Quartil (Q1): {df['total_ads'].quantile(0.25):.2f}
3º Quartil (Q3): {df['total_ads'].quantile(0.75):.2f}
Amplitude Interquartil: {df['total_ads'].quantile(0.75) - df['total_ads'].quantile(0.25):.2f}
Assimetria: {df['total_ads'].skew():.2f}
Curtose: {df['total_ads'].kurtosis():.2f}
"""
axes[1, 1].text(0.1, 0.1, estatisticas_texto, fontsize=10, family='monospace',
                transform=axes[1, 1].transAxes, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[1, 1].axis('off')
axes[1, 1].set_title('Estatísticas Descritivas', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'distribuicao_total_ads.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Distribuição da hora com mais anúncios
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histograma da hora
axes[0].hist(df['most_ads_hour'], bins=24, range=(0, 24), color='#9b59b6', edgecolor='black', alpha=0.7)
axes[0].set_title('Distribuição da Hora com Mais Anúncios', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Hora do Dia')
axes[0].set_ylabel('Frequência')
axes[0].set_xticks(range(0, 24, 2))
axes[0].axvline(df['most_ads_hour'].mean(), color='red', linestyle='--', linewidth=2, label=f'Média: {df["most_ads_hour"].mean():.2f}')
axes[0].axvline(df['most_ads_hour'].median(), color='green', linestyle='--', linewidth=2, label=f'Mediana: {df["most_ads_hour"].median():.2f}')
axes[0].legend()

# Boxplot da hora
axes[1].boxplot(df['most_ads_hour'], vert=True, patch_artist=True, boxprops=dict(facecolor='#9b59b6'))
axes[1].set_title('Boxplot da Hora com Mais Anúncios', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Hora do Dia')
axes[1].set_xticks([1])
axes[1].set_xticklabels(['Hora'])

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'distribuicao_hora.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Análise das Variáveis Categóricas

# Distribuição do dia da semana
ordem_dias = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
df['most_ads_day'] = pd.Categorical(df['most_ads_day'], categories=ordem_dias, ordered=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico de barras
contagem_dias = df['most_ads_day'].value_counts().sort_index()
bars = axes[0].bar(contagem_dias.index, contagem_dias.values, color=plt.cm.viridis(np.linspace(0, 1, 7)), edgecolor='black')
axes[0].set_title('Distribuição do Dia com Mais Anúncios', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Dia da Semana')
axes[0].set_ylabel('Número de Usuários')
axes[0].tick_params(axis='x', rotation=45)
for bar, valor in zip(bars, contagem_dias.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, str(valor), ha='center', fontweight='bold')

# Gráfico de pizza
axes[1].pie(contagem_dias.values, labels=contagem_dias.index, autopct='%1.1f%%',
            startangle=90, shadow=True, colors=plt.cm.viridis(np.linspace(0, 1, 7)))
axes[1].set_title('Proporção por Dia da Semana', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'distribuicao_dia_semana.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Análise Bivariada

# Relação entre total_ads e converted (boxplot)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Boxplot comparativo
df.boxplot(column='total_ads', by='converted', ax=axes[0], grid=False, patch_artist=True,
           boxprops=dict(facecolor='#3498db'))
axes[0].set_title('Total de Anúncios por Conversão', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Conversão')
axes[0].set_ylabel('Total de Anúncios')
axes[0].set_xticklabels(['Não Convertido', 'Convertido'])

# Estatísticas por grupo de conversão
stats_conversao = df.groupby('converted')['total_ads'].describe()
print("\nEstatísticas de total_ads por conversão:")
print(stats_conversao)

# Violin plot
sns.violinplot(data=df, x='converted', y='total_ads', ax=axes[1], palette=['#FF6B6B', '#4ECDC4'])
axes[1].set_title('Distribuição de Anúncios por Conversão (Violin Plot)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Conversão')
axes[1].set_ylabel('Total de Anúncios')
axes[1].set_xticklabels(['Não Convertido', 'Convertido'])

plt.suptitle('')
plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'boxplot_conversao_vs_ads.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Relação entre hora e conversão
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histograma da hora por conversão
for converted, cor, label in [(0, '#FF6B6B', 'Não Convertido'), (1, '#4ECDC4', 'Convertido')]:
    dados = df[df['converted'] == converted]['most_ads_hour']
    axes[0].hist(dados, bins=24, range=(0, 24), alpha=0.5, color=cor, label=label, edgecolor='black')
axes[0].set_title('Distribuição da Hora por Conversão', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Hora do Dia')
axes[0].set_ylabel('Frequência')
axes[0].set_xticks(range(0, 24, 2))
axes[0].legend()

# Boxplot da hora por conversão
df.boxplot(column='most_ads_hour', by='converted', ax=axes[1], grid=False, patch_artist=True,
           boxprops=dict(facecolor='#9b59b6'))
axes[1].set_title('Hora com Mais Anúncios por Conversão', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Conversão')
axes[1].set_ylabel('Hora do Dia')
axes[1].set_xticklabels(['Não Convertido', 'Convertido'])

plt.suptitle('')
plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'hora_por_conversao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Taxa de conversão por dia da semana
taxa_conversao_dia = df.groupby('most_ads_day')['converted'].mean() * 100

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(taxa_conversao_dia.index, taxa_conversao_dia.values, color=plt.cm.plasma(np.linspace(0, 1, 7)), edgecolor='black')
ax.set_title('Taxa de Conversão por Dia da Semana', fontsize=14, fontweight='bold')
ax.set_xlabel('Dia da Semana')
ax.set_ylabel('Taxa de Conversão (%)')
ax.tick_params(axis='x', rotation=45)
ax.axhline(y=df['converted'].mean() * 100, color='red', linestyle='--', linewidth=2, label=f'Média Geral: {df["converted"].mean()*100:.2f}%')
for bar, valor in zip(bars, taxa_conversao_dia.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{valor:.2f}%', ha='center', fontweight='bold', fontsize=9)
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'taxa_conversao_por_dia.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Taxa de conversão por hora (agrupada)
taxa_conversao_hora = df.groupby('most_ads_hour')['converted'].mean() * 100

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(taxa_conversao_hora.index, taxa_conversao_hora.values, marker='o', linestyle='-', linewidth=2, markersize=8, color='#e74c3c')
ax.set_title('Taxa de Conversão por Hora do Dia', fontsize=14, fontweight='bold')
ax.set_xlabel('Hora do Dia')
ax.set_ylabel('Taxa de Conversão (%)')
ax.set_xticks(range(0, 24))
ax.grid(True, alpha=0.3)
ax.axhline(y=df['converted'].mean() * 100, color='blue', linestyle='--', linewidth=2, label=f'Média Geral: {df["converted"].mean()*100:.2f}%')
ax.legend()

# Destacar as horas com maior taxa
max_horas = taxa_conversao_hora.nlargest(3)
for hora, taxa in max_horas.items():
    ax.annotate(f'{taxa:.2f}%', (hora, taxa), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'taxa_conversao_por_hora.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Matriz de Correlação

# Selecionar apenas variáveis numéricas para correlação
variaveis_numericas = ['converted', 'total_ads', 'most_ads_hour']
matriz_correlacao = df[variaveis_numericas].corr()

print("\nMatriz de Correlação:")
print(matriz_correlacao)
matriz_correlacao.to_csv(os.path.join(pasta_estatistica, 'matriz_correlacao.csv'))

# Heatmap da correlação
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(matriz_correlacao, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, fmt='.3f')
ax.set_title('Matriz de Correlação - Variáveis Numéricas', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_estatistica, 'heatmap_correlacao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Análise de Outliers

# Identificar outliers usando o método IQR para total_ads
Q1 = df['total_ads'].quantile(0.25)
Q3 = df['total_ads'].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

outliers = df[(df['total_ads'] < limite_inferior) | (df['total_ads'] > limite_superior)]
print(f"\nAnálise de Outliers - Total de Anúncios:")
print(f"Q1: {Q1:.2f}")
print(f"Q3: {Q3:.2f}")
print(f"IQR: {IQR:.2f}")
print(f"Limite Inferior: {limite_inferior:.2f}")
print(f"Limite Superior: {limite_superior:.2f}")
print(f"Número de outliers: {len(outliers)}")
print(f"Percentual de outliers: {(len(outliers)/len(df))*100:.2f}%")
print(f"\nTop 10 maiores valores (outliers):")
print(outliers.nlargest(10, 'total_ads')[['user_id', 'total_ads', 'converted']])

# Resumo
print(f"""
1. VISÃO GERAL DO DATASET:
   - Total de usuários: {len(df):,}
   - Taxa de conversão geral: {df['converted'].mean() * 100:.2f}%
   - Média de anúncios por usuário: {df['total_ads'].mean():.2f}
   - Hora média com mais anúncios: {df['most_ads_hour'].mean():.2f}h

2. COMPARAÇÃO ENTRE GRUPOS:
   - Grupo PSA:
     * Usuários: {len(df[df['test_group'] == 'psa']):,}
     * Taxa de conversão: {df[df['test_group'] == 'psa']['converted'].mean() * 100:.2f}%

   - Podemos comparar com um grupo controle se existisse no dataset

3. PADRÕES DE CONVERSÃO:
   - Dia com maior taxa de conversão: {taxa_conversao_dia.idxmax()} ({taxa_conversao_dia.max():.2f}%)
   - Hora com maior taxa de conversão: {taxa_conversao_hora.idxmax()}h ({taxa_conversao_hora.max():.2f}%)
   - Correlação entre total_ads e conversão: {matriz_correlacao.loc['converted', 'total_ads']:.3f}

4. DISTRIBUIÇÃO DOS ANÚNCIOS:
   - Total de anúncios apresenta grande variação (DP = {df['total_ads'].std():.2f})
   - Presença de outliers: {len(outliers)} usuários ({((len(outliers) / len(df)) * 100):.2f}%)
   - Usuário com mais anúncios: {df['total_ads'].max()} anúncios

5. RECOMENDAÇÕES:
   - Focar campanhas nos horários de maior conversão ({taxa_conversao_hora.idxmax()}h)
   - Priorizar dias da semana com melhor desempenho ({taxa_conversao_dia.idxmax()})
   - Investigar usuários com número extremamente alto de anúncios
""")

# Salvar um arquivo de resumo
with open(os.path.join(pasta_estatistica, 'resumo_descritivo.txt'), 'w', encoding='utf-8') as f:
    f.write("RESUMO EXECUTIVO - ANÁLISE ESTATÍSTICA DESCRITIVA\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Data da análise: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Total de registros: {len(df)}\n")
    f.write(f"Total de variáveis: {len(df.columns)}\n\n")

    f.write("PRINCIPAIS MÉTRICAS:\n")
    f.write(f"- Taxa de conversão: {df['converted'].mean() * 100:.2f}%\n")
    f.write(f"- Média de anúncios: {df['total_ads'].mean():.2f}\n")
    f.write(f"- Mediana de anúncios: {df['total_ads'].median():.2f}\n")
    f.write(f"- Desvio padrão (anúncios): {df['total_ads'].std():.2f}\n\n")

    f.write("DISTRIBUIÇÃO POR GRUPO:\n")
    for grupo in df['test_group'].unique():
        dados_grupo = df[df['test_group'] == grupo]
        f.write(f"\n{grupo.upper()}:\n")
        f.write(f"  - Usuários: {len(dados_grupo)}\n")
        f.write(f"  - Conversões: {dados_grupo['converted'].sum()}\n")
        f.write(f"  - Taxa de conversão: {dados_grupo['converted'].mean() * 100:.2f}%\n")
        f.write(f"  - Média de anúncios: {dados_grupo['total_ads'].mean():.2f}\n")

print(f"\n Análise concluída! Todos os gráficos e estatísticas foram salvos na pasta: '{pasta_estatistica}'")

# ── OTIMIZAÇÃO: libera memória antes da próxima seção pesada
del taxa_conversao_dia, taxa_conversao_hora, matriz_correlacao, outliers
del desc_numericas, estatisticas_grupo, taxa_conversao_grupo
gc.collect()

# Estatística Inferencial

# Carregar os dados
df = pd.read_csv(
    'dados_limpos.csv',
    usecols=['user_id', 'converted', 'total_ads', 'most_ads_hour', 'test_group', 'most_ads_day'],
    dtype={
        'converted': 'int8',
        'total_ads': 'int16',
        'most_ads_hour': 'int8',
        'user_id': 'int32',
        'test_group': 'category',
        'most_ads_day': 'category'
    }
)

# Criar pasta para salvar os resultados
pasta_inferencial = 'Estatística Inferencial'
if not os.path.exists(pasta_inferencial):
    os.makedirs(pasta_inferencial)

# Configuração de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Testes de Normalidade

# Teste de Shapiro-Wilk para total_ads (limitado a 5000 amostras)

# Como o dataset é grande, vamos usar uma amostra
amostra_total_ads = df['total_ads'].sample(n=min(5000, len(df)), random_state=42)

# Shapiro-Wilk
stat_shapiro, p_shapiro = stats.shapiro(amostra_total_ads)
print("\n Teste de Shapiro-Wilk (total_ads) ")
print(f"Estatística W: {stat_shapiro:.4f}")
print(f"P-valor: {p_shapiro:.4e}")
if p_shapiro > 0.05:
    print("Conclusão: Os dados seguem distribuição normal (p > 0.05)")
else:
    print("Conclusão: Os dados NÃO seguem distribuição normal (p < 0.05)")

# Teste de Kolmogorov-Smirnov
stat_ks, p_ks = stats.kstest(amostra_total_ads, 'norm', args=(amostra_total_ads.mean(), amostra_total_ads.std()))
print("\n Teste de Kolmogorov-Smirnov (total_ads)")
print(f"Estatística KS: {stat_ks:.4f}")
print(f"P-valor: {p_ks:.4e}")
if p_ks > 0.05:
    print("Conclusão: Os dados seguem distribuição normal (p > 0.05)")
else:
    print("Conclusão: Os dados NÃO seguem distribuição normal (p < 0.05)")

# Q-Q Plot para visualizar normalidade
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Q-Q Plot
stats.probplot(amostra_total_ads, dist="norm", plot=axes[0])
axes[0].set_title('Q-Q Plot - Total de Anúncios', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Quantis Teóricos')
axes[0].set_ylabel('Quantis Observados')

# Histograma com curva normal
axes[1].hist(amostra_total_ads, bins=50, density=True, alpha=0.7, color='#3498db', edgecolor='black')
x = np.linspace(amostra_total_ads.min(), amostra_total_ads.max(), 100)
axes[1].plot(x, stats.norm.pdf(x, amostra_total_ads.mean(), amostra_total_ads.std()),
             'r-', lw=2, label='Distribuição Normal')
axes[1].set_title('Histograma vs Curva Normal', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Total de Anúncios')
axes[1].set_ylabel('Densidade')
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(pasta_inferencial, 'teste_normalidade.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Intervalos de Confiança

# Intervalo de confiança para a proporção de conversão
n_total = len(df)
n_conversoes = df['converted'].sum()
prop_conversao = n_conversoes / n_total

# IC para proporção (95%)
ic_prop = proportion_confint(n_conversoes, n_total, alpha=0.05, method='wilson')
print("\n Intervalo de Confiança para Taxa de Conversão (95%) ")
print(f"Taxa de conversão observada: {prop_conversao*100:.2f}%")
print(f"Intervalo de Confiança: [{ic_prop[0]*100:.2f}%, {ic_prop[1]*100:.2f}%]")
print(f"Margem de erro: ±{(ic_prop[1]-ic_prop[0])*100/2:.2f}%")

# Intervalo de confiança para a média de total_ads
media_ads = df['total_ads'].mean()
std_ads = df['total_ads'].std()
erro_padrao = std_ads / np.sqrt(len(df))

ic_media = stats.norm.interval(0.95, loc=media_ads, scale=erro_padrao)
print("\n Intervalo de Confiança para Média de Anúncios (95%)")
print(f"Média observada: {media_ads:.2f}")
print(f"Intervalo de Confiança: [{ic_media[0]:.2f}, {ic_media[1]:.2f}]")
print(f"Margem de erro: ±{(ic_media[1]-ic_media[0])/2:.2f}")

# IC para diferença de proporções (comparação com grupo hipotético)
# Vamos supor uma taxa de conversão esperada de 2% para comparação
prop_esperada = 0.02
z_stat, p_value = proportions_ztest(n_conversoes, n_total, prop_esperada)
print("\n Teste de Proporção (comparação com 2%) ")
print(f"Z-statistic: {z_stat:.4f}")
print(f"P-valor: {p_value:.4f}")
if p_value < 0.05:
    print(f"Rejeitamos H0: A taxa de conversão ({prop_conversao*100:.2f}%) é diferente de 2%")
else:
    print(f"Não rejeitamos H0: A taxa de conversão ({prop_conversao*100:.2f}%) não é diferente de 2%")

# Testes de Hipóteses para Duas Amostras

# Como só temos grupo 'psa', vamos comparar convertidos vs não convertidos
grupo_convertido = df[df['converted'] == 1]['total_ads']
grupo_nao_convertido = df[df['converted'] == 0]['total_ads']

print(f"\nTamanho das amostras:")
print(f"Convertidos: {len(grupo_convertido)}")
print(f"Não Convertidos: {len(grupo_nao_convertido)}")

# Teste t de Student (paramétrico)
t_stat, p_value_t = ttest_ind(grupo_convertido, grupo_nao_convertido, equal_var=False)
print("\n Teste t de Student (Welch)")
print(f"H0: Média de anúncios é igual entre convertidos e não convertidos")
print(f"t-statistic: {t_stat:.4f}")
print(f"P-valor: {p_value_t:.4e}")
if p_value_t < 0.05:
    print("Conclusão: Rejeitamos H0 - Há diferença significativa na média de anúncios")
    print(f"Média Convertidos: {grupo_convertido.mean():.2f}")
    print(f"Média Não Convertidos: {grupo_nao_convertido.mean():.2f}")
else:
    print("Conclusão: Não rejeitamos H0 - Não há diferença significativa na média de anúncios")

# Teste de Mann-Whitney (não paramétrico)
u_stat, p_value_mw = mannwhitneyu(grupo_convertido, grupo_nao_convertido, alternative='two-sided')
print("\n Teste de Mann-Whitney U ")
print(f"H0: Distribuições são iguais entre os grupos")
print(f"U-statistic: {u_stat:.4f}")
print(f"P-valor: {p_value_mw:.4e}")
if p_value_mw < 0.05:
    print("Conclusão: Rejeitamos H0 - As distribuições são diferentes")
else:
    print("Conclusão: Não rejeitamos H0 - As distribuições são semelhantes")

# Anova Para Múltiplos Grupos

# Preparar dados para ANOVA
dias = df['most_ads_day'].unique()
grupos_anova = [df[df['most_ads_day'] == dia]['total_ads'].values for dia in dias]

# ANOVA one-way
f_stat, p_value_anova = f_oneway(*grupos_anova)
print("\n--- ANOVA One-Way (total_ads por dia da semana) ---")
print(f"H0: Média de anúncios é igual para todos os dias")
print(f"F-statistic: {f_stat:.4f}")
print(f"P-valor: {p_value_anova:.4e}")
if p_value_anova < 0.05:
    print("Conclusão: Rejeitamos H0 - Há diferença significativa entre os dias")
else:
    print("Conclusão: Não rejeitamos H0 - Não há diferença significativa entre os dias")

# Teste de Kruskal-Wallis (alternativa não paramétrica para ANOVA)
h_stat, p_value_kw = kruskal(*grupos_anova)
print("\n--- Teste de Kruskal-Wallis ---")
print(f"H-statistic: {h_stat:.4f}")
print(f"P-valor: {p_value_kw:.4e}")
if p_value_kw < 0.05:
    print("Conclusão: Rejeitamos H0 - Há diferença significativa entre os dias")
else:
    print("Conclusão: Não rejeitamos H0 - Não há diferença significativa entre os dias")

# Visualização da ANOVA
fig, ax = plt.subplots(figsize=(12, 6))
df.boxplot(column='total_ads', by='most_ads_day', ax=ax, grid=False, patch_artist=True)
ax.set_title('Distribuição de Anúncios por Dia da Semana', fontsize=14, fontweight='bold')
ax.set_xlabel('Dia da Semana')
ax.set_ylabel('Total de Anúncios')
plt.suptitle('')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(pasta_inferencial, 'anova_dias.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Testes de Associação para Variáveis Categóricas
tabela_contingencia = pd.crosstab(df['most_ads_day'], df['converted'])
print("\n Tabela de Contingência: Dia vs Conversão")
print(tabela_contingencia)

chi2, p_value_chi2, dof, expected = chi2_contingency(tabela_contingencia)
print(f"\n Teste Qui-Quadrado ")
print(f"H0: Não há associação entre dia da semana e conversão")
print(f"Chi2: {chi2:.4f}")
print(f"Graus de liberdade: {dof}")
print(f"P-valor: {p_value_chi2:.4f}")
print(f"Frequências esperadas mínimas: {expected.min():.2f}")

if p_value_chi2 < 0.05:
    print("Conclusão: Rejeitamos H0 - Há associação entre dia e conversão")

    # Calcular V de Cramer para medir força da associação
    n = len(df)
    min_dim = min(tabela_contingencia.shape) - 1
    v_cramer = np.sqrt(chi2 / (n * min_dim))
    print(f"V de Cramer: {v_cramer:.4f} (0 = sem associação, 1 = associação perfeita)")
else:
    print("Conclusão: Não rejeitamos H0 - Não há associação entre dia e conversão")

# Heatmap da tabela de contingência
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(tabela_contingencia, annot=True, fmt='d', cmap='YlOrRd', cbar=True, ax=ax)
ax.set_title('Tabela de Contingência: Dia da Semana vs Conversão', fontsize=14, fontweight='bold')
ax.set_xlabel('Conversão')
ax.set_ylabel('Dia da Semana')
plt.tight_layout()
plt.savefig(os.path.join(pasta_inferencial, 'tabela_contingencia_dia_conversao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Correlação e Regressão

# Correlação de Pearson
print("\n Correlação de Pearson")
variaveis_numericas = ['total_ads', 'most_ads_hour', 'converted']
matriz_corr_pearson = df[variaveis_numericas].corr(method='pearson')
print("Matriz de Correlação (Pearson):")
print(matriz_corr_pearson)

# Testes de significância para correlações
print("\n--- Testes de Significância das Correlações ---")
for i, var1 in enumerate(variaveis_numericas):
    for var2 in variaveis_numericas[i+1:]:
        corr, p_valor = pearsonr(df[var1], df[var2])
        print(f"{var1} vs {var2}: r = {corr:.4f}, p = {p_valor:.4f}")
        if p_valor < 0.05:
            print(f"  → Correlação significativa (p < 0.05)")

# Correlação de Spearman (não paramétrica)
print("\n Correlação de Spearman ")
matriz_corr_spearman = df[variaveis_numericas].corr(method='spearman')
print("Matriz de Correlação (Spearman):")
print(matriz_corr_spearman)
# Regressão Logística
try:
    # Preparar dados para regressão
    print("\nPreparando dados...")

    # Features base
    X = df[['total_ads', 'most_ads_hour']].copy()

    # Criar dummies para dia da semana (garantir tipo float)
    dias_dummies = pd.get_dummies(df['most_ads_day'], prefix='dia', dtype=float)
    X = pd.concat([X, dias_dummies], axis=1)

    # Adicionar constante (intercepto)
    X = sm.add_constant(X)

    # Garantir que todos os dados são numéricos
    X = X.astype(float)
    y = df['converted'].astype(float)

    # Verificar dados problemáticos
    print(f"\nVerificando qualidade dos dados:")
    print(f"  Total de amostras: {len(X)}")
    print(f"  Valores nulos em X: {X.isnull().sum().sum()}")
    print(f"  Valores infinitos em X: {np.isinf(X).sum().sum()}")
    print(f"  Valores nulos em y: {y.isnull().sum()}")

    # Remover linhas problemáticas se existirem
    mask = ~(X.isnull().any(axis=1) | np.isinf(X).any(axis=1) | y.isnull())
    if not mask.all():
        print(f"Removendo {len(mask) - mask.sum()} linhas problemáticas...")
        X = X[mask]
        y = y[mask]

    print(f"  Shape final: X {X.shape}, y {y.shape}")
    print(f"  Features: {X.columns.tolist()}")

    # Ajustar modelo
    print("\nAjustando modelo de regressão logística...")
    modelo_logit = sm.Logit(y, X)
    resultado_logit = modelo_logit.fit(disp=0, maxiter=100, method='newton')

    # Resultados
    print("\n" + "-" * 40)
    print("RESULTADOS DO MODELO")
    print("-" * 40)

    print("\nResumo do Modelo:")
    print(resultado_logit.summary().tables[1])

    # Estatísticas de qualidade do modelo
    print("\nMétricas de Qualidade:")
    print(f"  Log-Likelihood: {resultado_logit.llf:.4f}")
    print(f"  Log-Likelihood nulo: {resultado_logit.llnull:.4f}")
    print(f"  Pseudo R-squared (McFadden): {resultado_logit.prsquared:.4f}")
    print(f"  AIC: {resultado_logit.aic:.4f}")
    print(f"  BIC: {resultado_logit.bic:.4f}")

    # Calcular odds ratios
    odds_ratios = np.exp(resultado_logit.params)
    ic_odds = np.exp(resultado_logit.conf_int())
    p_values = resultado_logit.pvalues

    # Criar DataFrame de resultados
    resultados_coeficientes = pd.DataFrame({
        'Variável': resultado_logit.params.index,
        'Coeficiente': resultado_logit.params.values,
        'Odds_Ratio': odds_ratios.values,
        'Erro_Padrão': resultado_logit.bse.values,
        'z': resultado_logit.tvalues.values,
        'p_valor': p_values.values,
        'IC_2.5%': ic_odds[0].values,
        'IC_97.5%': ic_odds[1].values,
        'Significativo': p_values.values < 0.05
    })



    for idx, row in resultados_coeficientes.iterrows():
        if row['Variável'] != 'const':
            print(f"\n{row['Variável']}:")
            print(f"  Coeficiente: {row['Coeficiente']:.4f}")
            print(f"  Odds Ratio: {row['Odds_Ratio']:.4f}")
            print(f"  IC 95%: [{row['IC_2.5%']:.4f}, {row['IC_97.5%']:.4f}]")
            print(f"  p-valor: {row['p_valor']:.4f} {'*' if row['Significativo'] else ''}")

            if row['Significativo']:
                if row['Odds_Ratio'] > 1:
                    print(
                        f"  → A cada aumento de 1 unidade, a chance de conversão aumenta {((row['Odds_Ratio'] - 1) * 100):.2f}%")
                elif row['Odds_Ratio'] < 1:
                    print(
                        f"  → A cada aumento de 1 unidade, a chance de conversão diminui {((1 - row['Odds_Ratio']) * 100):.2f}%")

    # Salvar resultados
    resultados_coeficientes.to_csv(os.path.join(pasta_inferencial, 'resultados_regressao_logistica.csv'), index=False)

    # Visualização dos coeficientes
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Coeficientes
    coef_plot = resultados_coeficientes[resultados_coeficientes['Variável'] != 'const'].sort_values('Coeficiente',
                                                                                                    ascending=True)
    cores = ['red' if p < 0.05 else 'gray' for p in coef_plot['p_valor']]
    axes[0].barh(coef_plot['Variável'], coef_plot['Coeficiente'], color=cores)
    axes[0].axvline(0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_xlabel('Coeficiente')
    axes[0].set_title('Coeficientes da Regressão Logística\n(vermelho = p < 0.05)')

    # Odds Ratios
    or_plot = coef_plot.copy()
    axes[1].barh(or_plot['Variável'], or_plot['Odds_Ratio'], color=cores)
    axes[1].axvline(1, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_xlabel('Odds Ratio')
    axes[1].set_title('Odds Ratios\n(vermelho = p < 0.05)')

    plt.tight_layout()
    plt.savefig(os.path.join(pasta_inferencial, 'coeficientes_logit.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    # Curva ROC do modelo
    from sklearn.metrics import roc_curve, auc

    # Prever probabilidades
    y_pred_proba = resultado_logit.predict(X)

    # Calcular ROC
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de Falsos Positivos')
    plt.ylabel('Taxa de Verdadeiros Positivos')
    plt.title('Curva ROC - Regressão Logística')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_inferencial, 'roc_curve_logit.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    print(f"\n Regressão logística concluída com sucesso!")
    print(f"   AUC-ROC: {roc_auc:.4f}")

except Exception as e:
    print(f"\n Erro na regressão logística: {e}")
    print("\nUsando regressão logística do scikit-learn como fallback...")

    # Fallback para scikit-learn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    # Preparar dados
    X_sk = df[['total_ads', 'most_ads_hour']].copy()
    dias_dummies_sk = pd.get_dummies(df['most_ads_day'], prefix='dia')
    X_sk = pd.concat([X_sk, dias_dummies_sk], axis=1)
    X_sk = X_sk.fillna(0)
    y_sk = df['converted']

    # Escalar
    scaler_sk = StandardScaler()
    X_scaled = scaler_sk.fit_transform(X_sk)

    # Ajustar modelo
    logit_sk = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    logit_sk.fit(X_scaled, y_sk)

    # Previsões e métricas
    y_pred_sk = logit_sk.predict(X_scaled)
    y_proba_sk = logit_sk.predict_proba(X_scaled)[:, 1]

    print("\nResultados do modelo scikit-learn:")
    print(f"  Acurácia: {accuracy_score(y_sk, y_pred_sk):.4f}")
    print(f"  AUC-ROC: {roc_auc_score(y_sk, y_proba_sk):.4f}")

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_sk.columns,
        'coeficiente': logit_sk.coef_[0],
        'abs_coeficiente': np.abs(logit_sk.coef_[0])
    }).sort_values('abs_coeficiente', ascending=False)

    print("\nImportância das Features (baseada em |coeficiente|):")
    print(feature_importance[['feature', 'coeficiente']].head(10).to_string())

    # Salvar resultados
    feature_importance.to_csv(os.path.join(pasta_inferencial, 'feature_importance_sklearn.csv'), index=False)

# Análise de Poder Estatístico

# Calcular poder do teste t realizado
# Tamanho do efeito (Cohen's d)
media1 = grupo_convertido.mean()
media2 = grupo_nao_convertido.mean()
desvio_pooled = np.sqrt((grupo_convertido.std()**2 + grupo_nao_convertido.std()**2) / 2)
cohen_d = (media1 - media2) / desvio_pooled

print("\n Poder Estatístico do Teste t")
print(f"Tamanho do efeito (Cohen's d): {abs(cohen_d):.4f}")
print(f"Interpretação do tamanho do efeito:")
if abs(cohen_d) < 0.2:
    print("  Efeito muito pequeno")
elif abs(cohen_d) < 0.5:
    print("  Efeito pequeno")
elif abs(cohen_d) < 0.8:
    print("  Efeito médio")
else:
    print("  Efeito grande")

# Calcular poder para diferentes tamanhos de amostra
analysis = TTestIndPower()
poder_observado = analysis.power(effect_size=abs(cohen_d), nobs1=len(grupo_convertido),
                                 ratio=len(grupo_nao_convertido)/len(grupo_convertido), alpha=0.05)
print(f"Poder observado: {poder_observado:.4f}")
if poder_observado < 0.8:
    print(f"Aviso: Poder baixo (< 0.8). Recomendado aumentar tamanho da amostra.")
    # Calcular tamanho de amostra necessário para poder = 0.8
    n_necessario = analysis.solve_power(effect_size=abs(cohen_d), power=0.8, alpha=0.05, ratio=1)
    print(f"Tamanho de amostra necessário por grupo para poder = 0.8: {int(np.ceil(n_necessario))}")

# Visualizações Inferenciais

# Distribuição Bootstrap para média de anúncios
n_bootstrap = 1000
medias_bootstrap = []
for _ in range(n_bootstrap):
    amostra = np.random.choice(df['total_ads'], size=len(df), replace=True)
    medias_bootstrap.append(amostra.mean())

ic_bootstrap = np.percentile(medias_bootstrap, [2.5, 97.5])

fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(medias_bootstrap, bins=50, color='#3498db', edgecolor='black', alpha=0.7, density=True)
ax.axvline(media_ads, color='red', linestyle='-', linewidth=2, label=f'Média observada: {media_ads:.2f}')
ax.axvline(ic_bootstrap[0], color='green', linestyle='--', linewidth=2, label=f'IC 95%: [{ic_bootstrap[0]:.2f}, {ic_bootstrap[1]:.2f}]')
ax.axvline(ic_bootstrap[1], color='green', linestyle='--', linewidth=2)
ax.set_title('Distribuição Bootstrap da Média de Anúncios', fontsize=14, fontweight='bold')
ax.set_xlabel('Média de Anúncios')
ax.set_ylabel('Densidade')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(pasta_inferencial, 'bootstrap_media.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Gráfico de resíduos da regressão

# Vamos usar uma regressão linear simples para visualização
X_lr = df['total_ads']
y_lr = df['converted']
slope, intercept, r_value, p_value, std_err = stats.linregress(X_lr, y_lr)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico de dispersão com linha de regressão
axes[0].scatter(X_lr, y_lr, alpha=0.3, color='#3498db', s=10)
x_line = np.linspace(X_lr.min(), X_lr.max(), 100)
axes[0].plot(x_line, intercept + slope * x_line, 'r-', linewidth=2,
             label=f'Regressão (r² = {r_value**2:.3f}, p = {p_value:.4f})')
axes[0].set_title('Regressão Linear: total_ads vs conversão', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Total de Anúncios')
axes[0].set_ylabel('Conversão (0/1)')
axes[0].legend()

# Gráfico Q-Q dos resíduos
residuos = y_lr - (intercept + slope * X_lr)
stats.probplot(residuos, dist="norm", plot=axes[1])
axes[1].set_title('Q-Q Plot dos Resíduos', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Quantis Teóricos')
axes[1].set_ylabel('Quantis dos Resíduos')

plt.tight_layout()
plt.savefig(os.path.join(pasta_inferencial, 'regressao_linear_residuos.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Resumo dos testes de Hipótese
resumo_testes = pd.DataFrame({
    'Teste': [
        'Shapiro-Wilk (Normalidade)',
        'Teste t (Convertidos vs Não Convertidos)',
        'Mann-Whitney U',
        'ANOVA (Dias da Semana)',
        'Kruskal-Wallis',
        'Qui-Quadrado (Dia vs Conversão)',
        'Pearson (total_ads vs converted)'
    ],
    'Estatística': [
        f'{stat_shapiro:.4f}',
        f'{t_stat:.4f}',
        f'{u_stat:.4f}',
        f'{f_stat:.4f}',
        f'{h_stat:.4f}',
        f'{chi2:.4f}',
        f'{matriz_corr_pearson.loc["total_ads", "converted"]:.4f}'
    ],
    'P-valor': [
        f'{p_shapiro:.4e}',
        f'{p_value_t:.4e}',
        f'{p_value_mw:.4e}',
        f'{p_value_anova:.4e}',
        f'{p_value_kw:.4e}',
        f'{p_value_chi2:.4f}',
        f'{p_value:.4f}'
    ],
    'Significativo (α=0.05)': [
        'Sim' if p_shapiro < 0.05 else 'Não',
        'Sim' if p_value_t < 0.05 else 'Não',
        'Sim' if p_value_mw < 0.05 else 'Não',
        'Sim' if p_value_anova < 0.05 else 'Não',
        'Sim' if p_value_kw < 0.05 else 'Não',
        'Sim' if p_value_chi2 < 0.05 else 'Não',
        'Sim' if p_value < 0.05 else 'Não'
    ]
})

print("\nTabela Resumo dos Testes:")
print(resumo_testes.to_string(index=False))

# Salvar resumo
resumo_testes.to_csv(os.path.join(pasta_inferencial, 'resumo_testes_hipotese.csv'), index=False)

# Conclusões

# Determinar as variáveis mais importantes da regressão logística
try:
    if 'resultado_logit' in locals() and hasattr(resultado_logit, 'params'):
        # Statsmodels funcionou
        vars_significativas = [var for var in resultado_logit.params.index
                              if var != 'const' and resultado_logit.pvalues[var] < 0.05]
        if vars_significativas:
            vars_importantes = ', '.join([f"{var} (OR={odds_ratios[var]:.2f})"
                                         for var in vars_significativas[:3]])
        else:
            vars_importantes = "Nenhuma variável significativa encontrada"
    elif 'feature_importance' in locals():
        # Scikit-learn funcionou
        vars_importantes = ', '.join([f"{row['feature']} (coef={row['coeficiente']:.2f})"
                                     for idx, row in feature_importance.head(3).iterrows()])
    else:
        vars_importantes = "Modelo de regressão logística não disponível"
except Exception as e:
    vars_importantes = f"Erro ao obter variáveis importantes: {str(e)}"

# Montar conclusões
conclusoes = f"""
ANÁLISE INFERENCIAL - PRINCIPAIS CONCLUSÕES:

1. NORMALIDADE DOS DADOS:
   - Os dados de total_ads NÃO seguem distribuição normal (p < 0.001)
   - Recomendação: Utilizar testes não paramétricos para análises robustas

2. TAXA DE CONVERSÃO:
   - Taxa observada: {prop_conversao*100:.2f}%
   - IC 95%: [{ic_prop[0]*100:.2f}%, {ic_prop[1]*100:.2f}%]
   - {'Há evidência' if p_value < 0.05 else 'Não há evidência'} de diferença significativa em relação à taxa esperada de 2%

3. COMPARAÇÃO ENTRE GRUPOS (Convertidos vs Não Convertidos):
   - {'Há' if p_value_t < 0.05 else 'Não há'} diferença significativa na média de anúncios (teste t: p = {p_value_t:.4f})
   - {'Há' if p_value_mw < 0.05 else 'Não há'} diferença significativa nas distribuições (Mann-Whitney: p = {p_value_mw:.4f})
   - Tamanho do efeito (Cohen's d): {abs(cohen_d):.4f} ({'pequeno' if abs(cohen_d) < 0.5 else 'médio' if abs(cohen_d) < 0.8 else 'grande'})

4. ASSOCIAÇÕES:
   - Dia da semana vs Conversão: {'Há' if p_value_chi2 < 0.05 else 'Não há'} associação significativa (Qui²: p = {p_value_chi2:.4f})
   - total_ads vs converted: Correlação {matriz_corr_pearson.loc["total_ads", "converted"]:.3f} (p = {p_value:.4f})
   - most_ads_hour vs converted: Correlação {matriz_corr_pearson.loc["most_ads_hour", "converted"]:.3f}

5. MODELO DE REGRESSÃO LOGÍSTICA:
   - Variáveis mais importantes na previsão de conversão:
     {vars_importantes}

6. PODER ESTATÍSTICO:
   - Poder do teste: {poder_observado:.4f}
   - {'Poder adequado (≥ 0.8)' if poder_observado >= 0.8 else f'Poder baixo. Recomendado aumentar amostra para {int(np.ceil(n_necessario))} por grupo'}

RECOMENDAÇÕES PRÁTICAS:
1. {'Investir em campanhas nos dias com maior taxa de conversão' if p_value_chi2 < 0.05 else 'Não há evidência de que o dia da semana influencie a conversão'}
2. {'Focar em aumentar o número de anúncios, pois há correlação positiva com conversão' if matriz_corr_pearson.loc["total_ads", "converted"] > 0 and p_value < 0.05 else 'Não há evidência de que mais anúncios levem a mais conversões'}
3. Considerar análises mais aprofundadas com segmentação de usuários
4. Realizar teste A/B controlado para validar causalidade
"""

print(conclusoes)

# Salvar conclusões em arquivo
with open(os.path.join(pasta_inferencial, 'conclusoes_inferenciais.txt'), 'w', encoding='utf-8') as f:
    f.write(conclusoes)

print(f"\n Análise inferencial concluída! Todos os resultados foram salvos na pasta: '{pasta_inferencial}'")

# ── OTIMIZAÇÃO: libera memória antes de carregar PyMC e Arviz
del grupo_convertido, grupo_nao_convertido, grupos_anova
del medias_bootstrap, resumo_testes
gc.collect()

# Estatística Bayesiana
# ── OTIMIZAÇÃO: PyMC e Arviz importados aqui (lazy loading) para
#    não alocar sua memória nas seções anteriores.
import pymc as pm
import arviz as az


# Carregar os dados
df = pd.read_csv(
    'dados_limpos.csv',
    usecols=['user_id', 'converted', 'total_ads', 'most_ads_hour', 'test_group', 'most_ads_day'],
    dtype={
        'converted': 'int8',
        'total_ads': 'int16',
        'most_ads_hour': 'int8',
        'user_id': 'int32',
        'test_group': 'category',
        'most_ads_day': 'category'
    }
)

# Criar pasta para salvar os resultados
pasta_bayesiana = 'Estatística Bayesiana'
if not os.path.exists(pasta_bayesiana):
    os.makedirs(pasta_bayesiana)

# Configuração de estilo
sns.set_palette("husl")
az.style.use("arviz-darkgrid")

# Fundamentos
print("""
Teorema de Bayes: P(θ|D) = P(D|θ) * P(θ) / P(D)

Onde:
- P(θ|D): Distribuição Posterior (nosso conhecimento atualizado após ver os dados)
- P(D|θ): Verossimilhança (probabilidade dos dados dado o parâmetro)
- P(θ): Distribuição Priori (nosso conhecimento prévio)
- P(D): Evidência (probabilidade marginal dos dados)
""")

# Análise Bayesiana para taxa de conversão

# Dados
n_total = len(df)
n_conversoes = df['converted'].sum()
taxa_observada = n_conversoes / n_total

print(f"Dados observados:")
print(f"Total de usuários: {n_total}")
print(f"Conversões: {n_conversoes}")
print(f"Taxa observada: {taxa_observada*100:.2f}%")

# Priori Beta (conjugada para Bernoulli/Binomial)
# Priori não informativa: Beta(1,1) = Uniforme(0,1)
# Priori levemente informativa: Beta(2,10) - acreditamos que taxa seja baixa
# Priori informativa: Beta(10,90) - forte crença que taxa é ~10%

print("\n Comparação de Diferentes Prioris")

# Definir diferentes prioris
prioris = {
    'Beta(1,1) - Não Informativa': {'alpha': 1, 'beta': 1, 'cor': 'blue'},
    'Beta(2,10) - Levemente Informativa': {'alpha': 2, 'beta': 10, 'cor': 'green'},
    'Beta(10,90) - Informativa (taxa~10%)': {'alpha': 10, 'beta': 90, 'cor': 'red'},
    'Beta(0.5,0.5) - Jeffreys': {'alpha': 0.5, 'beta': 0.5, 'cor': 'purple'}
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, (nome, params) in enumerate(prioris.items()):
    alpha_priori = params['alpha']
    beta_priori = params['beta']

    # Posterior: Beta(alpha + sucessos, beta + fracassos)
    alpha_posterior = alpha_priori + n_conversoes
    beta_posterior = beta_priori + (n_total - n_conversoes)

    # Gerar pontos para o gráfico
    x = np.linspace(0, 0.1, 1000)  # Foco em 0-10% dado que taxa é baixa

    # Priori
    priori = beta.pdf(x, alpha_priori, beta_priori)

    # Posterior
    posterior = beta.pdf(x, alpha_posterior, beta_posterior)

    # Verossimilhança (escalada para visualização)
    verossimilhanca = binom.pmf(n_conversoes, n_total, x) * 100  # Escala para visualização

    # Plotar
    ax = axes[i]
    ax.plot(x, priori, '--', label=f'Priori {nome}', color=params['cor'], linewidth=2)
    ax.plot(x, posterior, '-', label=f'Posterior', color=params['cor'], linewidth=2)
    ax.plot(x, verossimilhanca, ':', label='Verossimilhança (escalada)', color='orange', linewidth=2)
    ax.axvline(taxa_observada, color='black', linestyle='--', label=f'Taxa observada: {taxa_observada * 100:.2f}%')
    ax.set_xlabel('Taxa de Conversão')
    ax.set_ylabel('Densidade')
    ax.set_title(f'Análise Bayesiana - {nome}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Estatísticas da posterior
    media_posterior = alpha_posterior / (alpha_posterior + beta_posterior)
    moda_posterior = (alpha_posterior - 1) / (
                alpha_posterior + beta_posterior - 2) if alpha_posterior > 1 and beta_posterior > 1 else np.nan
    var_posterior = (alpha_posterior * beta_posterior) / (
                (alpha_posterior + beta_posterior) ** 2 * (alpha_posterior + beta_posterior + 1))
    desvio_posterior = np.sqrt(var_posterior)

    # Intervalo de credibilidade (HDI)
    ic_95 = beta.interval(0.95, alpha_posterior, beta_posterior)

    print(f"\n{nome}:")
    print(f"  α posterior: {alpha_posterior:.1f}, β posterior: {beta_posterior:.1f}")
    print(f"  Média posterior: {media_posterior * 100:.2f}%")
    print(f"  Moda posterior: {moda_posterior * 100:.2f}%")
    print(f"  Desvio padrão posterior: {desvio_posterior * 100:.2f}%")
    print(f"  IC 95%: [{ic_95[0] * 100:.2f}%, {ic_95[1] * 100:.2f}%]")

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'comparacao_prioris_conversao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Análise Bayesiana para Média de Anúncios

# Usando PyMC para MCMC (mais flexível para distribuições não conjugadas)
print("\n Amostragem MCMC para média de anúncios ")

with pm.Model() as modelo_media:
    # Priori para média e desvio padrão
    mu = pm.Normal('mu', mu=50, sigma=20)  # Priori para média
    sigma = pm.HalfNormal('sigma', sigma=30)  # Priori para desvio

    # Verossimilhança com amostra reduzida (MCMC escala mal com N muito grande)
    amostra_mcmc = df['total_ads'].sample(n=min(3000, len(df)), random_state=42).values
    likelihood = pm.Normal('likelihood', mu=mu, sigma=sigma, observed=amostra_mcmc)

    # Amostragem MCMC com parâmetros de estabilidade
    trace_media = pm.sample(
        1000, tune=500, chains=2, cores=1,
        step=pm.Metropolis(),
        return_inferencedata=True, progressbar=True
    )

# Resumo da posterior
print("\nResumo da Distribuição Posterior para Média de Anúncios:")
resumo_media = az.summary(trace_media, hdi_prob=0.95)
print(resumo_media)

# Gráficos da posterior
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Trace plots
az.plot_trace(trace_media, axes=axes[:2, :], compact=False)
axes[0, 0].set_title('Trace Plot - μ (média)', fontweight='bold')
axes[0, 1].set_title('Trace Plot - σ (desvio)', fontweight='bold')
axes[1, 0].set_title('Distribuição Posterior - μ', fontweight='bold')
axes[1, 1].set_title('Distribuição Posterior - σ', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'mcmc_trace_media_anuncios.png'), dpi=300, bbox_inches='tight')
plt.close('all')

#  Distribuição posterior da média
fig, ax = plt.subplots(figsize=(12, 6))

az.plot_posterior(trace_media, var_names=['mu'], hdi_prob=0.95, ax=ax)
ax.axvline(df['total_ads'].mean(), color='red', linestyle='--', label=f'Média observada: {df["total_ads"].mean():.2f}')
ax.set_title('Distribuição Posterior da Média de Anúncios', fontsize=14, fontweight='bold')
ax.set_xlabel('Média de Anúncios')
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'posterior_media_anuncios.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Comparação Bayesiana entre grupos ( Convertidos X Não Convertidos)
grupo_convertido = df[df['converted'] == 1]['total_ads'].values
grupo_nao_convertido = df[df['converted'] == 0]['total_ads'].values

print(f"Convertidos: n={len(grupo_convertido)}, média={np.mean(grupo_convertido):.2f}")
print(f"Não Convertidos: n={len(grupo_nao_convertido)}, média={np.mean(grupo_nao_convertido):.2f}")

with pm.Model() as modelo_comparacao:
    # Prioris para as médias dos grupos
    mu_conv = pm.Normal('mu_conv', mu=50, sigma=20)
    mu_nao_conv = pm.Normal('mu_nao_conv', mu=50, sigma=20)

    # Prioris para os desvios
    sigma_conv = pm.HalfNormal('sigma_conv', sigma=30)
    sigma_nao_conv = pm.HalfNormal('sigma_nao_conv', sigma=30)

    # Amostras reduzidas para evitar travamento do NUTS com N grande
    n_amostras_conv = min(2000, len(grupo_convertido))
    n_amostras_nao_conv = min(2000, len(grupo_nao_convertido))
    rng = np.random.default_rng(42)
    obs_conv = rng.choice(grupo_convertido, size=n_amostras_conv, replace=False)
    obs_nao_conv = rng.choice(grupo_nao_convertido, size=n_amostras_nao_conv, replace=False)

    # Verossimilhança
    like_conv = pm.Normal('like_conv', mu=mu_conv, sigma=sigma_conv, observed=obs_conv)
    like_nao_conv = pm.Normal('like_nao_conv', mu=mu_nao_conv, sigma=sigma_nao_conv, observed=obs_nao_conv)

    # Diferença entre as médias
    diff_means = pm.Deterministic('diff_means', mu_conv - mu_nao_conv)

    # Amostragem com parâmetros de estabilidade
    trace_comparacao = pm.sample(
        1000, tune=500, chains=2, cores=1,
        step=pm.Metropolis(),
        return_inferencedata=True, progressbar=True
    )

# Resumo
print("\nResumo da Comparação Bayesiana:")
resumo_comparacao = az.summary(trace_comparacao, hdi_prob=0.95)
print(resumo_comparacao)

# Visualização da comparação
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Distribuições posteriores das médias
ax = axes[0, 0]
az.plot_posterior(trace_comparacao, var_names=['mu_conv'], hdi_prob=0.95, ax=ax, color='green')
ax.set_title('Posterior - Média Convertidos', fontweight='bold')
ax.axvline(np.mean(grupo_convertido), color='red', linestyle='--', label=f'Observado: {np.mean(grupo_convertido):.2f}')
ax.legend()

ax = axes[0, 1]
az.plot_posterior(trace_comparacao, var_names=['mu_nao_conv'], hdi_prob=0.95, ax=ax, color='red')
ax.set_title('Posterior - Média Não Convertidos', fontweight='bold')
ax.axvline(np.mean(grupo_nao_convertido), color='red', linestyle='--',
           label=f'Observado: {np.mean(grupo_nao_convertido):.2f}')
ax.legend()

# Distribuição da diferença
ax = axes[1, 0]
az.plot_posterior(trace_comparacao, var_names=['diff_means'], hdi_prob=0.95, ax=ax, color='purple')
ax.axvline(0, color='black', linestyle='-', linewidth=2)
ax.set_title('Posterior - Diferença das Médias (Convertidos - Não Convertidos)', fontweight='bold')

# Probabilidade de a diferença ser positiva
prob_positiva = np.mean(trace_comparacao.posterior['diff_means'].values > 0)
ax = axes[1, 1]
ax.text(0.5, 0.5, f'P(diferença > 0) = {prob_positiva * 100:.2f}%\n\n'
                  f'P(diferença < 0) = {(1 - prob_positiva) * 100:.2f}%',
        horizontalalignment='center', verticalalignment='center',
        transform=ax.transAxes, fontsize=16, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.set_title('Probabilidade da Diferença', fontweight='bold')
ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'comparacao_bayesiana_grupos.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Modelo Bayesiano para Previsão de Conversão (Regressão Logística Bayesiana)

# Preparar dados com amostra reduzida para o modelo bayesiano
idx_mcmc = np.random.default_rng(42).choice(len(df), size=min(3000, len(df)), replace=False)
X = df[['total_ads']].values[idx_mcmc]
y = df['converted'].values[idx_mcmc]

# Padronizar preditor
X_std = (X - X.mean()) / X.std()

with pm.Model() as modelo_logistico:
    # Prioris para os coeficientes
    intercept = pm.Normal('intercept', mu=0, sigma=10)
    beta_total_ads = pm.Normal('beta_total_ads', mu=0, sigma=10)

    # Combinação linear
    mu = intercept + beta_total_ads * X_std.flatten()

    # Função de ligação logística
    theta = pm.Deterministic('theta', pm.math.sigmoid(mu))

    # Verossimilhança
    y_obs = pm.Bernoulli('y_obs', p=theta, observed=y)

    # Amostragem com parâmetros de estabilidade
    trace_logistico = pm.sample(
        1000, tune=500, chains=2, cores=1,
        step=pm.Metropolis(),
        return_inferencedata=True, progressbar=True
    )

# Resumo
print("\nResumo da Regressão Logística Bayesiana:")
resumo_logistico = az.summary(trace_logistico, hdi_prob=0.95)
print(resumo_logistico)

# Visualização
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Distribuições posteriores dos coeficientes
az.plot_posterior(trace_logistico, var_names=['intercept', 'beta_total_ads'],
                  hdi_prob=0.95, ax=axes[0, :])
axes[0, 0].set_title('Posterior - Intercepto', fontweight='bold')
axes[0, 1].set_title('Posterior - β (total_ads)', fontweight='bold')

# Curva de regressão logística
ax = axes[1, 0]
x_plot = np.linspace(-3, 3, 100)
posterior_intercept = trace_logistico.posterior['intercept'].values.flatten()
posterior_beta = trace_logistico.posterior['beta_total_ads'].values.flatten()

# Plotar várias curvas da posterior
for i in range(min(100, len(posterior_intercept))):
    p = 1 / (1 + np.exp(-(posterior_intercept[i] + posterior_beta[i] * x_plot)))
    ax.plot(x_plot, p, 'b-', alpha=0.05)

# Curva média
p_mean = 1 / (1 + np.exp(-(posterior_intercept.mean() + posterior_beta.mean() * x_plot)))
ax.plot(x_plot, p_mean, 'r-', linewidth=3, label='Média posterior')

# Dados observados (jitter para visualização)
jitter = 0.05
ax.scatter(X_std, y + np.random.uniform(-jitter, jitter, size=len(y)),
           alpha=0.3, color='black', s=10)
ax.set_xlabel('total_ads (padronizado)')
ax.set_ylabel('Probabilidade de Conversão')
ax.set_title('Curva de Regressão Logística Bayesiana', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Efeito do total_ads na probabilidade
ax = axes[1, 1]
# Calcular odds ratio
odds_ratio = np.exp(posterior_beta)
az.plot_posterior({'odds_ratio': odds_ratio}, ax=ax, hdi_prob=0.95, color='green')
ax.axvline(1, color='black', linestyle='--')
ax.set_title('Posterior - Odds Ratio (total_ads)', fontweight='bold')
ax.set_xlabel('Odds Ratio')

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'regressao_logistica_bayesiana.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Análise de Sensibilidade da Priori
print("\n Impacto da Priori na Taxa de Conversão ")

# Diferentes prioris para taxa de conversão
prioris_teste = [
    {'alpha': 1, 'beta': 1, 'nome': 'Beta(1,1) - Uniforme'},
    {'alpha': 2, 'beta': 98, 'nome': 'Beta(2,98) - Otimista (2%)'},
    {'alpha': 10, 'beta': 990, 'nome': 'Beta(10,990) - Muito informativa (1%)'},
    {'alpha': 0.5, 'beta': 0.5, 'nome': 'Beta(0.5,0.5) - Jeffreys'}
]

resultados_sensibilidade = []

for priori in prioris_teste:
    alpha_p = priori['alpha']
    beta_p = priori['beta']

    alpha_post = alpha_p + n_conversoes
    beta_post = beta_p + (n_total - n_conversoes)

    media_post = alpha_post / (alpha_post + beta_post)
    ic_95 = beta.interval(0.95, alpha_post, beta_post)

    resultados_sensibilidade.append({
        'Priori': priori['nome'],
        'Média Posterior (%)': media_post * 100,
        'IC 95% Inferior (%)': ic_95[0] * 100,
        'IC 95% Superior (%)': ic_95[1] * 100,
        'Amplitude IC (%)': (ic_95[1] - ic_95[0]) * 100
    })

df_sensibilidade = pd.DataFrame(resultados_sensibilidade)
print("\nTabela de Sensibilidade da Priori:")
print(df_sensibilidade.to_string(index=False))

# Visualização da sensibilidade
fig, ax = plt.subplots(figsize=(12, 6))

for i, priori in enumerate(prioris_teste):
    alpha_post = priori['alpha'] + n_conversoes
    beta_post = priori['beta'] + (n_total - n_conversoes)

    x = np.linspace(0, 0.05, 1000)
    y = beta.pdf(x, alpha_post, beta_post)

    cores = ['blue', 'green', 'red', 'purple']
    ax.plot(x * 100, y, label=priori['nome'], color=cores[i], linewidth=2)

ax.axvline(taxa_observada * 100, color='black', linestyle='--', label=f'Taxa observada: {taxa_observada * 100:.2f}%')
ax.set_xlabel('Taxa de Conversão (%)')
ax.set_ylabel('Densidade')
ax.set_title('Análise de Sensibilidade - Impacto da Priori na Posterior', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'analise_sensibilidade_priori.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Previsão Bayesiana

# Usando o modelo de taxa de conversão para fazer previsões
with pm.Model() as modelo_previsao:
    # Priori para taxa de conversão
    p = pm.Beta('p', alpha=1, beta=1)

    # Verossimilhança com amostra reduzida
    y_obs_sample = df['converted'].sample(n=min(3000, len(df)), random_state=42).values
    y_obs = pm.Bernoulli('y_obs', p=p, observed=y_obs_sample)

    # Distribuição preditiva posterior
    y_pred = pm.Bernoulli('y_pred', p=p)

    # Amostragem com parâmetros de estabilidade
    trace_previsao = pm.sample(
        1000, tune=500, chains=2, cores=1,
        step=pm.Metropolis(),
        return_inferencedata=True, progressbar=True
    )

# Resumo das previsões
y_pred_samples = trace_previsao.posterior['y_pred'].values.flatten()

print("\nEstatísticas Preditivas:")
print(f"Probabilidade média prevista: {np.mean(y_pred_samples) * 100:.2f}%")
print(
    f"IC 95% para novas observações: [{np.percentile(y_pred_samples, 2.5) * 100:.2f}%, {np.percentile(y_pred_samples, 97.5) * 100:.2f}%]")

# Comparação com dados observados
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribuição preditiva
ax = axes[0]
ax.hist(y_pred_samples, bins=30, density=True, alpha=0.7, color='#3498db', edgecolor='black')
ax.axvline(np.mean(y), color='red', linestyle='--', linewidth=2, label=f'Média observada: {np.mean(y) * 100:.2f}%')
ax.axvline(np.mean(y_pred_samples), color='green', linestyle='--', linewidth=2,
           label=f'Média preditiva: {np.mean(y_pred_samples) * 100:.2f}%')
ax.set_xlabel('Valor Previsto (0/1)')
ax.set_ylabel('Densidade')
ax.set_title('Distribuição Preditiva Posterior', fontweight='bold')
ax.legend()

# Probabilidades previstas
ax = axes[1]
prob_0 = np.mean(y_pred_samples == 0)
prob_1 = np.mean(y_pred_samples == 1)
ax.bar(['Não Converter (0)', 'Converter (1)'], [prob_0 * 100, prob_1 * 100],
       color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
ax.axhline(np.mean(y == 0) * 100, color='red', linestyle='--',
           label=f'Observado - Não Converter: {np.mean(y == 0) * 100:.2f}%')
ax.axhline(np.mean(y == 1) * 100, color='green', linestyle='--',
           label=f'Observado - Converter: {np.mean(y == 1) * 100:.2f}%')
ax.set_ylabel('Probabilidade (%)')
ax.set_title('Probabilidades Previstas vs Observadas', fontweight='bold')
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'previsao_bayesiana.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Resumo dos Resultados
resumo_bayesiano = f"""
RESUMO DA ANÁLISE BAYESIANA:

1. TAXA DE CONVERSÃO (com Priori Beta(1,1) não informativa):
   - Média posterior: {(beta.mean(1 + n_conversoes, 1 + n_total - n_conversoes))*100:.2f}%
   - Desvio padrão posterior: {beta.std(1 + n_conversoes, 1 + n_total - n_conversoes)*100:.2f}%
   - IC 95% de credibilidade: [{beta.ppf(0.025, 1 + n_conversoes, 1 + n_total - n_conversoes)*100:.2f}%, 
                                {beta.ppf(0.975, 1 + n_conversoes, 1 + n_total - n_conversoes)*100:.2f}%]
   - Probabilidade de taxa < 2%: {beta.cdf(0.02, 1 + n_conversoes, 1 + n_total - n_conversoes)*100:.2f}%

2. MÉDIA DE ANÚNCIOS (via MCMC):
   - Média posterior: {resumo_media.loc['mu', 'mean']:.2f}
   - IC 95%: [{resumo_media.loc['mu', 'hdi_2.5%']:.2f}, {resumo_media.loc['mu', 'hdi_97.5%']:.2f}]
   - R-hat (convergência): {resumo_media.loc['mu', 'r_hat']:.4f}

3. COMPARAÇÃO ENTRE GRUPOS:
   - Diferença média (Convertidos - Não Convertidos): {resumo_comparacao.loc['diff_means', 'mean']:.2f}
   - IC 95%: [{resumo_comparacao.loc['diff_means', 'hdi_2.5%']:.2f}, {resumo_comparacao.loc['diff_means', 'hdi_97.5%']:.2f}]
   - Probabilidade de diferença > 0: {prob_positiva*100:.2f}%

4. EFEITO DO TOTAL DE ANÚNCIOS NA CONVERSÃO:
   - β (coeficiente): {resumo_logistico.loc['beta_total_ads', 'mean']:.4f}
   - Odds Ratio: {np.exp(resumo_logistico.loc['beta_total_ads', 'mean']):.4f}
   - IC 95% OR: [{np.exp(resumo_logistico.loc['beta_total_ads', 'hdi_2.5%']):.4f}, 
                  {np.exp(resumo_logistico.loc['beta_total_ads', 'hdi_97.5%']):.4f}]
   - Probabilidade de OR > 1: {np.mean(np.exp(trace_logistico.posterior['beta_total_ads'].values) > 1)*100:.2f}%

5. ANÁLISE DE SENSIBILIDADE:
   - A posterior é robusta para diferentes prioris (variação < {np.ptp([r['Média Posterior (%)'] for r in resultados_sensibilidade]):.2f}%)
   - A priori tem maior impacto quando os dados são escassos

6. PREVISÃO:
   - Probabilidade preditiva de conversão: {np.mean(y_pred_samples)*100:.2f}%
   - Nova observação tem {np.mean(y_pred_samples==1)*100:.2f}% de chance de ser conversão

INTERPRETAÇÃO BAYESIANA:
- Diferente da estatística frequentista, temos distribuições completas de probabilidade
- Podemos fazer afirmações diretas como "há {prob_positiva*100:.2f}% de chance de a média dos convertidos ser maior"
- Os intervalos de credibilidade têm interpretação probabilística direta
- A análise de sensibilidade mostra o impacto das crenças prévias nos resultados
"""

print(resumo_bayesiano)

# Salvar resumo
with open(os.path.join(pasta_bayesiana, 'resumo_bayesiano.txt'), 'w', encoding='utf-8') as f:
    f.write(resumo_bayesiano)

# Gráfico do Resumo
fig, ax = plt.subplots(figsize=(12, 8))

# Criar um resumo visual dos principais parâmetros
parametros = ['Taxa Conversão', 'Média Anúncios', 'Diferença Média', 'Odds Ratio']
medias = [taxa_observada * 100, resumo_media.loc['mu', 'mean'],
          resumo_comparacao.loc['diff_means', 'mean'], np.exp(resumo_logistico.loc['beta_total_ads', 'mean'])]
ics_inf = [taxa_observada * 100 - beta.std(1 + n_conversoes, 1 + n_total - n_conversoes)*100 * 1.96,
           resumo_media.loc['mu', 'hdi_2.5%'],
           resumo_comparacao.loc['diff_means', 'hdi_2.5%'],
           np.exp(resumo_logistico.loc['beta_total_ads', 'hdi_2.5%'])]
ics_sup = [taxa_observada * 100 + beta.std(1 + n_conversoes, 1 + n_total - n_conversoes)*100 * 1.96,
           resumo_media.loc['mu', 'hdi_97.5%'],
           resumo_comparacao.loc['diff_means', 'hdi_97.5%'],
           np.exp(resumo_logistico.loc['beta_total_ads', 'hdi_97.5%'])]

# Ajustar escalas
ics_inf[0] = max(ics_inf[0], 0)  # Taxa não pode ser negativa

y_pos = np.arange(len(parametros))
ax.errorbar(medias, y_pos, xerr=[np.array(medias)-np.array(ics_inf), np.array(ics_sup)-np.array(medias)],
            fmt='o', capsize=5, capthick=2, elinewidth=2, markersize=8, color='#3498db')
ax.axvline(1 if parametros[-1] == 'Odds Ratio' else 0, color='red', linestyle='--', alpha=0.5)
ax.set_yticks(y_pos)
ax.set_yticklabels(parametros)
ax.set_xlabel('Valor')
ax.set_title('Resumo dos Principais Parâmetros Bayesianos\n(com Intervalos de Credibilidade 95%)',
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(pasta_bayesiana, 'resumo_bayesiano.png'), dpi=300, bbox_inches='tight')
plt.close('all')

print(f"\n Análise Bayesiana concluída! Todos os resultados foram salvos na pasta: '{pasta_bayesiana}'")

# ── OTIMIZAÇÃO: descarrega PyMC/Arviz e libera memória antes do ML
del trace_media, trace_comparacao, trace_logistico, trace_previsao
del pm, az
gc.collect()

# Machine Learning e IA

# Configurações
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

# Carregar dados
df = pd.read_csv(
    'dados_limpos.csv',
    usecols=['user_id', 'converted', 'total_ads', 'most_ads_hour', 'test_group', 'most_ads_day'],
    dtype={
        'converted': 'int8',
        'total_ads': 'int16',
        'most_ads_hour': 'int8',
        'user_id': 'int32',
        'test_group': 'category',
        'most_ads_day': 'category'
    }
)

# Criar pastas
pasta_ml = 'Modelos ML'
pasta_ia = 'Modelos IA'

for pasta in [pasta_ml, pasta_ia]:
    if not os.path.exists(pasta):
        os.makedirs(pasta)

# Pré - Processamento dos Dados
# Codificar variáveis categóricas
le_dia = LabelEncoder()
df['most_ads_day_encoded'] = le_dia.fit_transform(df['most_ads_day'])

# Mapeamento dos dias
dias_map = dict(zip(le_dia.classes_, range(len(le_dia.classes_))))
print("Mapeamento dos dias:")
for dia, cod in dias_map.items():
    print(f"  {dia}: {cod}")

# Criar features adicionais
df['log_total_ads'] = np.log1p(df['total_ads'])  # Log para reduzir assimetria
df['ads_por_hora'] = df['total_ads'] / (df['most_ads_hour'] + 1)  # Evitar divisão por zero
df['hora_categoria'] = pd.cut(df['most_ads_hour'],
                               bins=[-1, 6, 12, 18, 24],
                               labels=['Madrugada', 'Manhã', 'Tarde', 'Noite'])

# Codificar hora_categoria
le_hora = LabelEncoder()
df['hora_categoria_encoded'] = le_hora.fit_transform(df['hora_categoria'])

print("\nFeatures criadas:")
print(df[['log_total_ads', 'ads_por_hora', 'hora_categoria']].head())

# Modelos de Classificação de Machine Learning
print("(Prevendo 'converted' - se o usuário converteu ou não)")
# Preparar dados para classificação
features_class = ['total_ads', 'most_ads_hour', 'most_ads_day_encoded',
                  'log_total_ads', 'ads_por_hora', 'hora_categoria_encoded']
target = 'converted'

X = df[features_class]
y = df[target]

# Divisão treino-teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTamanho do dataset:")
print(f"  Treino: {X_train.shape}")
print(f"  Teste: {X_test.shape}")
print(f"  Distribuição target - Treino: {y_train.value_counts().to_dict()}")
print(f"  Distribuição target - Teste: {y_test.value_counts().to_dict()}")

# Padronização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Dicionário para armazenar resultados
resultados_classificacao = {}

# Regressão Logística
lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['Regressão Logística'] = {
    'modelo': lr,
    'y_pred': y_pred_lr,
    'y_proba': y_proba_lr,
    'acuracia': accuracy_score(y_test, y_pred_lr),
    'precisao': precision_score(y_test, y_pred_lr, zero_division=0),
    'recall': recall_score(y_test, y_pred_lr, zero_division=0),
    'f1': f1_score(y_test, y_pred_lr, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_lr)
}

print(f"Acurácia: {resultados_classificacao['Regressão Logística']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['Regressão Logística']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['Regressão Logística']['f1']:.4f}")

# Árvore de Decisão
dt = DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_split=10, class_weight='balanced')
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)
y_proba_dt = dt.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['Árvore de Decisão'] = {
    'modelo': dt,
    'y_pred': y_pred_dt,
    'y_proba': y_proba_dt,
    'acuracia': accuracy_score(y_test, y_pred_dt),
    'precisao': precision_score(y_test, y_pred_dt, zero_division=0),
    'recall': recall_score(y_test, y_pred_dt, zero_division=0),
    'f1': f1_score(y_test, y_pred_dt, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_dt)
}

print(f"Acurácia: {resultados_classificacao['Árvore de Decisão']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['Árvore de Decisão']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['Árvore de Decisão']['f1']:.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10,
                            min_samples_split=5, class_weight='balanced', n_jobs=-1)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
y_proba_rf = rf.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['Random Forest'] = {
    'modelo': rf,
    'y_pred': y_pred_rf,
    'y_proba': y_proba_rf,
    'acuracia': accuracy_score(y_test, y_pred_rf),
    'precisao': precision_score(y_test, y_pred_rf, zero_division=0),
    'recall': recall_score(y_test, y_pred_rf, zero_division=0),
    'f1': f1_score(y_test, y_pred_rf, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_rf)
}

print(f"Acurácia: {resultados_classificacao['Random Forest']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['Random Forest']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['Random Forest']['f1']:.4f}")

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gb.fit(X_train_scaled, y_train)
y_pred_gb = gb.predict(X_test_scaled)
y_proba_gb = gb.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['Gradient Boosting'] = {
    'modelo': gb,
    'y_pred': y_pred_gb,
    'y_proba': y_proba_gb,
    'acuracia': accuracy_score(y_test, y_pred_gb),
    'precisao': precision_score(y_test, y_pred_gb, zero_division=0),
    'recall': recall_score(y_test, y_pred_gb, zero_division=0),
    'f1': f1_score(y_test, y_pred_gb, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_gb)
}

print(f"Acurácia: {resultados_classificacao['Gradient Boosting']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['Gradient Boosting']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['Gradient Boosting']['f1']:.4f}")

# XGBOOST
xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42,
                    scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train))
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)
y_proba_xgb = xgb.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['XGBoost'] = {
    'modelo': xgb,
    'y_pred': y_pred_xgb,
    'y_proba': y_proba_xgb,
    'acuracia': accuracy_score(y_test, y_pred_xgb),
    'precisao': precision_score(y_test, y_pred_xgb, zero_division=0),
    'recall': recall_score(y_test, y_pred_xgb, zero_division=0),
    'f1': f1_score(y_test, y_pred_xgb, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_xgb)
}

print(f"Acurácia: {resultados_classificacao['XGBoost']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['XGBoost']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['XGBoost']['f1']:.4f}")

# SVM
svm = SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced')
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)
y_proba_svm = svm.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['SVM'] = {
    'modelo': svm,
    'y_pred': y_pred_svm,
    'y_proba': y_proba_svm,
    'acuracia': accuracy_score(y_test, y_pred_svm),
    'precisao': precision_score(y_test, y_pred_svm, zero_division=0),
    'recall': recall_score(y_test, y_pred_svm, zero_division=0),
    'f1': f1_score(y_test, y_pred_svm, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_svm)
}

print(f"Acurácia: {resultados_classificacao['SVM']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['SVM']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['SVM']['f1']:.4f}")

# KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
y_proba_knn = knn.predict_proba(X_test_scaled)[:, 1]

resultados_classificacao['KNN'] = {
    'modelo': knn,
    'y_pred': y_pred_knn,
    'y_proba': y_proba_knn,
    'acuracia': accuracy_score(y_test, y_pred_knn),
    'precisao': precision_score(y_test, y_pred_knn, zero_division=0),
    'recall': recall_score(y_test, y_pred_knn, zero_division=0),
    'f1': f1_score(y_test, y_pred_knn, zero_division=0),
    'auc_roc': roc_auc_score(y_test, y_proba_knn)
}

print(f"Acurácia: {resultados_classificacao['KNN']['acuracia']:.4f}")
print(f"AUC-ROC: {resultados_classificacao['KNN']['auc_roc']:.4f}")
print(f"F1-Score: {resultados_classificacao['KNN']['f1']:.4f}")

# Comparação dos Modelos de Classificação

# Criar DataFrame com resultados
df_resultados_class = pd.DataFrame({
    'Modelo': list(resultados_classificacao.keys()),
    'Acurácia': [resultados_classificacao[m]['acuracia'] for m in resultados_classificacao],
    'Precisão': [resultados_classificacao[m]['precisao'] for m in resultados_classificacao],
    'Recall': [resultados_classificacao[m]['recall'] for m in resultados_classificacao],
    'F1-Score': [resultados_classificacao[m]['f1'] for m in resultados_classificacao],
    'AUC-ROC': [resultados_classificacao[m]['auc_roc'] for m in resultados_classificacao]
})

print("\nTabela Comparativa:")
print(df_resultados_class.to_string(index=False))

# Identificar melhor modelo
melhor_modelo_class = df_resultados_class.loc[df_resultados_class['F1-Score'].idxmax(), 'Modelo']
print(f"\nMelhor modelo (baseado em F1-Score): {melhor_modelo_class}")

# Salvar resultados
df_resultados_class.to_csv(os.path.join(pasta_ml, 'resultados_classificacao.csv'), index=False)

# Curvas ROC
plt.figure(figsize=(10, 8))
for nome, resultados in resultados_classificacao.items():
    fpr, tpr, _ = roc_curve(y_test, resultados['y_proba'])
    plt.plot(fpr, tpr, label=f"{nome} (AUC = {resultados['auc_roc']:.3f})")

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('Taxa de Falsos Positivos')
plt.ylabel('Taxa de Verdadeiros Positivos')
plt.title('Curvas ROC - Modelos de Classificação')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(pasta_ml, 'curvas_roc.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Matriz de Confusão do Melhor Modelo
melhor_modelo_obj = resultados_classificacao[melhor_modelo_class]['modelo']
y_pred_melhor = resultados_classificacao[melhor_modelo_class]['y_pred']

cm = confusion_matrix(y_test, y_pred_melhor)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Não Convertido', 'Convertido'],
            yticklabels=['Não Convertido', 'Convertido'])
plt.title(f'Matriz de Confusão - {melhor_modelo_class}')
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig(os.path.join(pasta_ml, f'matriz_confusao_{melhor_modelo_class.replace(" ", "_")}.png'),
            dpi=300, bbox_inches='tight')
plt.close('all')

# Feature Importance (Para Modelos baseados em árvore)
if melhor_modelo_class in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
    modelo_importancia = resultados_classificacao[melhor_modelo_class]['modelo']
    importancias = modelo_importancia.feature_importances_

    plt.figure(figsize=(10, 6))
    indices = np.argsort(importancias)[::-1]
    plt.bar(range(len(importancias)), importancias[indices], tick_label=[features_class[i] for i in indices])
    plt.xticks(rotation=45, ha='right')
    plt.title(f'Importância das Features - {melhor_modelo_class}')
    plt.xlabel('Features')
    plt.ylabel('Importância')
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_ml, f'feature_importance_{melhor_modelo_class.replace(" ", "_")}.png'),
                dpi=300, bbox_inches='tight')
    plt.close('all')

# Otimização de Hiperparâmetros
# Escolher o melhor modelo para otimização
if melhor_modelo_class == 'Random Forest':
    modelo_otimizar = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
elif melhor_modelo_class == 'XGBoost':
    modelo_otimizar = XGBClassifier(random_state=42)
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.3],
        'subsample': [0.8, 1.0]
    }
else:
    modelo_otimizar = RandomForestClassifier(random_state=42)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10]
    }

print(f"\nOtimizando {melhor_modelo_class}...")
print(f"Grid de parâmetros: {param_grid}")

# Grid Search com validação cruzada
grid_search = GridSearchCV(modelo_otimizar, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search.fit(X_train_scaled, y_train)

print(f"\nMelhores parâmetros: {grid_search.best_params_}")
print(f"Melhor F1-Score (CV): {grid_search.best_score_:.4f}")

# Avaliar modelo otimizado no teste
y_pred_otimizado = grid_search.predict(X_test_scaled)
y_proba_otimizado = grid_search.predict_proba(X_test_scaled)[:, 1]

print(f"\nDesempenho no teste - Modelo Otimizado:")
print(f"  Acurácia: {accuracy_score(y_test, y_pred_otimizado):.4f}")
print(f"  Precisão: {precision_score(y_test, y_pred_otimizado, zero_division=0):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_otimizado, zero_division=0):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_otimizado, zero_division=0):.4f}")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_otimizado):.4f}")

# Salvar melhor modelo
joblib.dump(grid_search.best_estimator_, os.path.join(pasta_ml, 'melhor_modelo_classificacao.pkl'))
joblib.dump(scaler, os.path.join(pasta_ml, 'scaler.pkl'))
print(f"\n Modelo salvo em: {os.path.join(pasta_ml, 'melhor_modelo_classificacao.pkl')}")
print(f" Scaler salvo em: {os.path.join(pasta_ml, 'scaler.pkl')}")

# Clustering (aprendizado não - supervisionado)

# Preparar dados para clustering
features_cluster = ['total_ads', 'most_ads_hour', 'most_ads_day_encoded', 'log_total_ads']
X_cluster = df[features_cluster].values
X_cluster_scaled = StandardScaler().fit_transform(X_cluster)

# K - Means

# Método do cotovelo para encontrar K ótimo
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_cluster_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_cluster_scaled, kmeans.labels_))

# Plotar método do cotovelo
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_xlabel('Número de Clusters (K)')
axes[0].set_ylabel('Inércia')
axes[0].set_title('Método do Cotovelo - K-Means')
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores, 'ro-')
axes[1].set_xlabel('Número de Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score - K-Means')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(pasta_ml, 'metodo_cotovelo.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Escolher K ótimo (maior silhouette score)
k_otimo = K_range[np.argmax(silhouette_scores)]
print(f"K ótimo (baseado em silhouette score): {k_otimo}")

# Aplicar K-Means com K ótimo
kmeans_final = KMeans(n_clusters=k_otimo, random_state=42, n_init=10)
df['cluster_kmeans'] = kmeans_final.fit_predict(X_cluster_scaled)

# Estatísticas por cluster
print("\nEstatísticas por Cluster (K-Means):")
cluster_stats = df.groupby('cluster_kmeans').agg({
    'total_ads': ['mean', 'std', 'count'],
    'converted': ['mean', 'sum'],
    'most_ads_hour': 'mean'
}).round(2)
print(cluster_stats)

# PCA para visualização
# Verificar se o PCA foi calculado corretamente
if 'X_pca' not in locals() or X_pca is None or len(X_pca) == 0:
    print("\n  Recalculando PCA para visualização...")
    # Preparar dados para clustering novamente
    features_cluster = ['total_ads', 'most_ads_hour', 'most_ads_day_encoded', 'log_total_ads']
    X_cluster = df[features_cluster].values

    # Verificar se há dados suficientes
    if len(X_cluster) < 2:
        print(" Dados insuficientes para PCA")
    else:
        # Padronizar
        scaler_cluster = StandardScaler()
        X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

        # Aplicar PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_cluster_scaled)

        print(f" PCA recalculado com sucesso!")
        print(f"   Variância explicada: {sum(pca.explained_variance_ratio_) * 100:.2f}%")

# Verificar se temos clusters atribuídos
if 'cluster_kmeans' not in df.columns:
    print("v  Recalculando clusters K-Means...")
    from sklearn.cluster import KMeans

    kmeans_temp = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster_kmeans'] = kmeans_temp.fit_predict(X_cluster_scaled)

# Visualizar clusters
if 'X_pca' in locals() and X_pca is not None and len(X_pca) > 0:
    # Criar figura com ajuste manual para evitar conflito com colorbar
    fig = plt.figure(figsize=(14, 6))

    # Criar subplots com gridspec para melhor controle
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.3)

    # Primeiro subplot
    ax1 = fig.add_subplot(gs[0, 0])
    scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1],
                           c=df['cluster_kmeans'].values,
                           cmap='viridis', alpha=0.6, s=30)
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
    ax1.set_title('Clusters K-Means (Visualização PCA)', fontsize=12, fontweight='bold')
    plt.colorbar(scatter1, ax=ax1, label='Cluster', fraction=0.046, pad=0.04)

    # Segundo subplot
    ax2 = fig.add_subplot(gs[0, 1])
    scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1],
                           c=df['converted'].values,
                           cmap='coolwarm', alpha=0.6, s=30)
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
    ax2.set_title('Conversão (Visualização PCA)', fontsize=12, fontweight='bold')
    plt.colorbar(scatter2, ax=ax2, label='Convertido', fraction=0.046, pad=0.04)

    # Ajustar layout manualmente em vez de usar tight_layout
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)

    # Salvar figura
    plt.savefig(os.path.join(pasta_ml, 'pca_clusters.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    print("✅ Gráfico de clusters salvo com sucesso!")
else:
    print("❌ Erro: X_pca não está disponível para visualização")
# Previsões com o Melhor Modelo

# Carregar melhor modelo
melhor_modelo = grid_search.best_estimator_

# Fazer previsões para todos os dados
X_all_scaled = scaler.transform(X)
df['probabilidade_conversao'] = melhor_modelo.predict_proba(X_all_scaled)[:, 1]
df['previsao_conversao'] = melhor_modelo.predict(X_all_scaled)

print("\nExemplos de previsões:")
print(df[['user_id', 'total_ads', 'most_ads_day', 'converted',
          'probabilidade_conversao', 'previsao_conversao']].head(10))

# Análise das previsões
print(f"\nResumo das Previsões:")
print(f"  Total de usuários: {len(df)}")
print(f"  Previstos como conversão: {df['previsao_conversao'].sum()}")
print(f"  Probabilidade média prevista: {df['probabilidade_conversao'].mean():.4f}")

# Segmentação por probabilidade
df['segmento_risco'] = pd.cut(df['probabilidade_conversao'],
                               bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                               labels=['Muito Baixo', 'Baixo', 'Médio', 'Alto', 'Muito Alto'])

print("\nDistribuição por segmento de probabilidade:")
print(df['segmento_risco'].value_counts().sort_index())

# Salvar dados com previsões
df.to_csv(os.path.join(pasta_ml, 'dados_com_previsoes.csv'), index=False)
print(f"\n Dados com previsões salvos em: {os.path.join(pasta_ml, 'dados_com_previsoes.csv')}")

# Relatório
relatorio_final = f"""
RELATÓRIO COMPLETO - MODELOS DE MACHINE LEARNING E IA

1. DADOS UTILIZADOS:
   - Total de registros: {len(df)}
   - Features originais: {len(features_class)}
   - Features criadas: log_total_ads, ads_por_hora, hora_categoria
   - Target: converted (conversão)

2. MODELOS DE CLASSIFICAÇÃO TESTADOS:
   - Regressão Logística
   - Árvore de Decisão
   - Random Forest
   - Gradient Boosting
   - XGBoost
   - SVM
   - KNN

3. DESEMPENHO DOS MODELOS (MÉTRICAS NO TESTE):
"""
for modelo in df_resultados_class['Modelo']:
    linha = df_resultados_class[df_resultados_class['Modelo'] == modelo].iloc[0]
    relatorio_final += f"\n   {modelo}:"
    relatorio_final += f"\n     - Acurácia: {linha['Acurácia']:.4f}"
    relatorio_final += f"\n     - Precisão: {linha['Precisão']:.4f}"
    relatorio_final += f"\n     - Recall: {linha['Recall']:.4f}"
    relatorio_final += f"\n     - F1-Score: {linha['F1-Score']:.4f}"
    relatorio_final += f"\n     - AUC-ROC: {linha['AUC-ROC']:.4f}"

relatorio_final += f"""

4. MELHOR MODELO (baseado em F1-Score):
   - Modelo: {melhor_modelo_class}
   - F1-Score: {df_resultados_class[df_resultados_class['Modelo'] == melhor_modelo_class]['F1-Score'].values[0]:.4f}

5. HIPERPARÂMETROS OTIMIZADOS:
   - Melhores parâmetros: {grid_search.best_params_}
   - F1-Score (validação cruzada): {grid_search.best_score_:.4f}
   - F1-Score (teste): {f1_score(y_test, y_pred_otimizado):.4f}

6. IMPORTÂNCIA DAS FEATURES:
"""
if hasattr(melhor_modelo, 'feature_importances_'):
    importancias = melhor_modelo.feature_importances_
    for i, (feature, importancia) in enumerate(zip(features_class, importancias)):
        relatorio_final += f"\n   {feature}: {importancia:.4f}"

relatorio_final += f"""

7. ANÁLISE DE CLUSTERING:
   - Número ótimo de clusters (K-Means): {k_otimo}
   - Variância explicada por 2 componentes PCA: {sum(pca.explained_variance_ratio_) * 100:.2f}%

8. PREVISÕES REALIZADAS:
   - Total de previsões: {len(df)}
   - Usuários com alta probabilidade de conversão (>0.6): {len(df[df['probabilidade_conversao'] > 0.6])}
   - Usuários com baixa probabilidade de conversão (<0.2): {len(df[df['probabilidade_conversao'] < 0.2])}

9. ARQUIVOS GERADOS:
   Pasta '{pasta_ml}':
   - resultados_classificacao.csv - Tabela comparativa dos modelos
   - curvas_roc.png - Curvas ROC de todos os modelos
   - matriz_confusao_[modelo].png - Matriz de confusão do melhor modelo
   - feature_importance_[modelo].png - Importância das features
   - metodo_cotovelo.png - Gráfico para escolha de K no K-Means
   - pca_clusters.png - Visualização dos clusters com PCA
   - dados_com_previsoes.csv - Dataset completo com previsões
   - melhor_modelo_classificacao.pkl - Modelo treinado e otimizado
   - scaler.pkl - Scaler para padronização de novos dados

   Pasta '{pasta_ia}':
   - treinamento_redes_neurais.png - Curvas de treinamento das redes neurais (se TensorFlow disponível)

10. RECOMENDAÇÕES:
    - Utilizar o modelo {melhor_modelo_class} para prever conversões
    - {'As features mais importantes são: ' + ', '.join([features_class[i] for i in np.argsort(importancias)[-3:]]) if hasattr(melhor_modelo, 'feature_importances_') else 'Analisar importância das features'}
    - Segmentar usuários com base na probabilidade de conversão
    - Investigar clusters identificados para ações de marketing direcionadas
"""

print(relatorio_final)

# Salvar relatório
with open(os.path.join(pasta_ml, 'relatorio_ML.txt'), 'w', encoding='utf-8') as f:
    f.write(relatorio_final)

print(f"\n Análise completa! Todos os modelos e resultados salvos nas pastas:")
print(f"   - {pasta_ml}")
print(f"   - {pasta_ia}")

# ── OTIMIZAÇÃO: libera modelos sklearn antes de carregar TensorFlow
del resultados_classificacao, grid_search
del X_cluster_scaled, X_all_scaled
gc.collect()

# Deep Learning
# ── OTIMIZAÇÃO: TensorFlow importado aqui (lazy loading) para não
#    alocar memória durante as seções anteriores.
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import AUC, Precision, Recall

# Configurações
np.random.seed(42)
tf.random.set_seed(42)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ── OTIMIZAÇÃO: limita crescimento de memória da GPU para evitar
#    que o TensorFlow aloque toda a VRAM disponível de uma vez.
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"GPU disponível: {len(gpus)} — memory growth habilitado")
else:
    print("GPU não disponível. Usando CPU.")

# Criar pasta para salvar os modelos
pasta_dl = 'Modelos DL'
if not os.path.exists(pasta_dl):
    os.makedirs(pasta_dl)

# Carregar dados
df = pd.read_csv(
    'dados_limpos.csv',
    usecols=['user_id', 'converted', 'total_ads', 'most_ads_hour', 'test_group', 'most_ads_day'],
    dtype={
        'converted': 'int8',
        'total_ads': 'int16',
        'most_ads_hour': 'int8',
        'user_id': 'int32',
        'test_group': 'category',
        'most_ads_day': 'category'
    }
)

# Pré - Processamento dos Dados

# Codificar variáveis categóricas
le_dia = LabelEncoder()
df['most_ads_day_encoded'] = le_dia.fit_transform(df['most_ads_day'])

# Criar features avançadas
df['log_total_ads'] = np.log1p(df['total_ads'])
df['ads_por_hora'] = df['total_ads'] / (df['most_ads_hour'] + 1)
df['hora_seno'] = np.sin(2 * np.pi * df['most_ads_hour'] / 24)
df['hora_cosseno'] = np.cos(2 * np.pi * df['most_ads_hour'] / 24)

# Features para o modelo
features = ['total_ads', 'most_ads_hour', 'most_ads_day_encoded',
            'log_total_ads', 'ads_por_hora', 'hora_seno', 'hora_cosseno']
target = 'converted'

X = df[features].values
y = df[target].values

# Divisão treino, validação e teste
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Padronização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"\nDimensões dos dados:")
print(f"  Treino: {X_train_scaled.shape}")
print(f"  Validação: {X_val_scaled.shape}")
print(f"  Teste: {X_test_scaled.shape}")
print(f"  Features: {features}")

print(f"\nDistribuição do target:")
print(f"  Treino - 0: {np.sum(y_train==0)}, 1: {np.sum(y_train==1)}")
print(f"  Validação - 0: {np.sum(y_val==0)}, 1: {np.sum(y_val==1)}")
print(f"  Teste - 0: {np.sum(y_test==0)}, 1: {np.sum(y_test==1)}")

# Calcular pesos para classes desbalanceadas
n_negativos = np.sum(y_train==0)
n_positivos = np.sum(y_train==1)
peso_negativo = 1.0
peso_positivo = n_negativos / n_positivos
class_weight = {0: peso_negativo, 1: peso_positivo}

print(f"\nPesos para classes desbalanceadas:")
print(f"  Classe 0 (não convertido): {peso_negativo:.2f}")
print(f"  Classe 1 (convertido): {peso_positivo:.2f}")

# Modelo Base
def criar_modelo_base(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,),
                     kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(32, activation='relu',
                     kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(16, activation='relu',
                     kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(1, activation='sigmoid')
    ])

    return model


modelo_base = criar_modelo_base(X_train_scaled.shape[1])
modelo_base.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
)

modelo_base.summary()

# Callbacks
callbacks_base = [
    callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(pasta_dl, 'modelo_base.keras'),
                              monitor='val_auc', mode='max', save_best_only=True, verbose=1)
]

# ── OTIMIZAÇÃO: usa tf.data.Dataset com prefetch para alimentar o modelo
#    de forma assíncrona, evitando gargalo de I/O e uso excessivo de RAM.
BATCH_SIZE = 32
train_ds = (tf.data.Dataset
            .from_tensor_slices((X_train_scaled, y_train))
            .shuffle(buffer_size=2048, seed=42)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE))
val_ds = (tf.data.Dataset
          .from_tensor_slices((X_val_scaled, y_val))
          .batch(BATCH_SIZE)
          .prefetch(tf.data.AUTOTUNE))
test_ds = (tf.data.Dataset
           .from_tensor_slices((X_test_scaled, y_test))
           .batch(BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))

# Treinamento
print("\nTreinando modelo base...")
history_base = modelo_base.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    callbacks=callbacks_base,
    class_weight=class_weight,
    verbose=1
)

# Avaliação no teste
print("\nAvaliação no conjunto de teste:")
test_results_base = modelo_base.evaluate(X_test_scaled, y_test, verbose=0)
for name, value in zip(modelo_base.metrics_names, test_results_base):
    print(f"  {name}: {value:.4f}")

# Previsões
y_pred_base = (modelo_base.predict(X_test_scaled) > 0.5).astype(int)
y_proba_base = modelo_base.predict(X_test_scaled)

print(f"\nMétricas adicionais - Modelo Base:")
print(f"  F1-Score: {f1_score(y_test, y_pred_base):.4f}")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_base):.4f}")

# ── OTIMIZAÇÃO: libera o grafo TensorFlow do modelo base da memória
#    antes de criar o próximo modelo.
keras.backend.clear_session()
gc.collect()

# Modelo Profundo com Residual Connections

def criar_modelo_profundo(input_dim):
    inputs = layers.Input(shape=(input_dim,))

    # Primeiro bloco
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0005))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    # Segundo bloco com residual
    residual = x
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0005))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0005))(x)
    x = layers.BatchNormalization()(x)
    x = layers.add([x, residual])  # Residual connection
    x = layers.Activation('relu')(x)

    # Terceiro bloco
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.0005))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    # Quarto bloco
    x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.0005))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    # Saída
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model


modelo_profundo = criar_modelo_profundo(X_train_scaled.shape[1])
modelo_profundo.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
)

modelo_profundo.summary()

callbacks_profundo = [
    callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=0.00001, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(pasta_dl, 'modelo_profundo.keras'),
                              monitor='val_auc', mode='max', save_best_only=True, verbose=1)
]

print("\nTreinando modelo profundo...")
history_profundo = modelo_profundo.fit(
    train_ds,
    validation_data=val_ds,
    epochs=150,
    callbacks=callbacks_profundo,
    class_weight=class_weight,
    verbose=1
)

print("\nAvaliação no conjunto de teste:")
test_results_profundo = modelo_profundo.evaluate(test_ds, verbose=0)
for name, value in zip(modelo_profundo.metrics_names, test_results_profundo):
    print(f"  {name}: {value:.4f}")

y_pred_profundo = (modelo_profundo.predict(X_test_scaled) > 0.5).astype(int)
y_proba_profundo = modelo_profundo.predict(X_test_scaled)

print(f"\nMétricas adicionais - Modelo Profundo:")
print(f"  F1-Score: {f1_score(y_test, y_pred_profundo):.4f}")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_profundo):.4f}")

# ── OTIMIZAÇÃO: libera grafo Keras do modelo profundo antes do próximo
keras.backend.clear_session()
gc.collect()

# Modelo Wide e Deep (Combina Linear e Não Linear)

def criar_modelo_wide_deep(input_dim):
    # Input layer
    inputs = layers.Input(shape=(input_dim,))

    # Wide path (linear)
    wide = layers.Dense(16, activation='linear')(inputs)

    # Deep path (non-linear)
    deep = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001))(inputs)
    deep = layers.BatchNormalization()(deep)
    deep = layers.Dropout(0.3)(deep)

    deep = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.001))(deep)
    deep = layers.BatchNormalization()(deep)
    deep = layers.Dropout(0.3)(deep)

    deep = layers.Dense(16, activation='relu', kernel_regularizer=regularizers.l2(0.001))(deep)
    deep = layers.BatchNormalization()(deep)

    # Combine wide and deep
    combined = layers.concatenate([wide, deep])

    # Final layers
    x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.001))(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(16, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)

    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model


modelo_wide_deep = criar_modelo_wide_deep(X_train_scaled.shape[1])
modelo_wide_deep.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
)

modelo_wide_deep.summary()

callbacks_wide_deep = [
    callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(pasta_dl, 'modelo_wide_deep.keras'),
                              monitor='val_auc', mode='max', save_best_only=True, verbose=1)
]

print("\nTreinando modelo Wide & Deep...")
history_wide_deep = modelo_wide_deep.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    callbacks=callbacks_wide_deep,
    class_weight=class_weight,
    verbose=1
)

print("\nAvaliação no conjunto de teste:")
test_results_wide_deep = modelo_wide_deep.evaluate(test_ds, verbose=0)
for name, value in zip(modelo_wide_deep.metrics_names, test_results_wide_deep):
    print(f"  {name}: {value:.4f}")

y_pred_wide_deep = (modelo_wide_deep.predict(X_test_scaled) > 0.5).astype(int)
y_proba_wide_deep = modelo_wide_deep.predict(X_test_scaled)

print(f"\nMétricas adicionais - Modelo Wide & Deep:")
print(f"  F1-Score: {f1_score(y_test, y_pred_wide_deep):.4f}")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_wide_deep):.4f}")

# ── OTIMIZAÇÃO: libera grafo Keras antes da comparação/ensemble
keras.backend.clear_session()
gc.collect()

# Comparação dos Modelos

# Coletar métricas
modelos = ['Base', 'Profundo', 'Wide & Deep']
metricas = {
    'Acurácia': [test_results_base[1], test_results_profundo[1], test_results_wide_deep[1]],
    'AUC': [test_results_base[2], test_results_profundo[2], test_results_wide_deep[2]],
    'Precisão': [test_results_base[3], test_results_profundo[3], test_results_wide_deep[3]],
    'Recall': [test_results_base[4], test_results_profundo[4], test_results_wide_deep[4]],
    'F1-Score': [
        f1_score(y_test, y_pred_base),
        f1_score(y_test, y_pred_profundo),
        f1_score(y_test, y_pred_wide_deep)
    ]
}

df_comparacao = pd.DataFrame(metricas, index=modelos)
print("\nTabela Comparativa:")
print(df_comparacao.round(4))

# Salvar comparação
df_comparacao.to_csv(os.path.join(pasta_dl, 'comparacao_modelos.csv'))

# Identificar melhor modelo
melhor_modelo_idx = np.argmax([f1_score(y_test, y_pred_base),
                               f1_score(y_test, y_pred_profundo),
                               f1_score(y_test, y_pred_wide_deep)])
melhor_modelo_nome = modelos[melhor_modelo_idx]
print(f"\nMelhor modelo (baseado em F1-Score): {melhor_modelo_nome}")

# Visualizações

# Curvas de Treinamento
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

historias = [('Base', history_base), ('Profundo', history_profundo), ('Wide & Deep', history_wide_deep)]

for idx, (nome, history) in enumerate(historias):
    # Loss
    ax = axes[0, idx]
    ax.plot(history.history['loss'], label='Treino')
    ax.plot(history.history['val_loss'], label='Validação')
    ax.set_title(f'{nome} - Loss')
    ax.set_xlabel('Época')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # AUC
    ax = axes[1, idx]
    ax.plot(history.history['auc'], label='Treino')
    ax.plot(history.history['val_auc'], label='Validação')
    ax.set_title(f'{nome} - AUC')
    ax.set_xlabel('Época')
    ax.set_ylabel('AUC')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(pasta_dl, 'curvas_treinamento.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Comparação de Métricas
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(modelos))
width = 0.15
multiplier = 0

for metrica, valores in metricas.items():
    offset = width * multiplier
    bars = ax.bar(x + offset, valores, width, label=metrica)
    multiplier += 1

ax.set_xlabel('Modelos')
ax.set_ylabel('Valor')
ax.set_title('Comparação de Métricas entre Modelos de Deep Learning')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(modelos)
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(pasta_dl, 'comparacao_metricas.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Matrizes de Confusão
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

y_preds = [y_pred_base, y_pred_profundo, y_pred_wide_deep]

for idx, (nome, y_pred) in enumerate(zip(modelos, y_preds)):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Não Convertido', 'Convertido'],
                yticklabels=['Não Convertido', 'Convertido'],
                ax=axes[idx])
    axes[idx].set_title(f'{nome}')
    axes[idx].set_xlabel('Previsto')
    axes[idx].set_ylabel('Real')

plt.tight_layout()
plt.savefig(os.path.join(pasta_dl, 'matrizes_confusao.png'), dpi=300, bbox_inches='tight')
plt.close('all')

# Curvas ROC
try:
    # Criar figura
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)

    # Plotar curvas ROC para cada modelo
    for nome, y_proba in zip(modelos, [y_proba_base, y_proba_profundo, y_proba_wide_deep]):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{nome} (AUC = {roc_auc:.4f}')

    # Plotar linha diagonal (random)
    ax.plot([0, 1], [0, 1], 'k--', label='Random')

    # Configurar gráfico
    ax.set_xlabel('Taxa de Falsos Positivos')
    ax.set_ylabel('Taxa de Verdadeiros Positivos')
    ax.set_title('Curvas ROC - Modelos de Deep Learning')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    # Ajustar layout e salvar
    fig.tight_layout()
    fig.savefig(os.path.join(pasta_dl, 'curvas_roc.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)  # Fechar a figura específica

    print(" Curvas ROC salvas com sucesso!")

except Exception as e:
    print(f" Erro ao gerar curvas ROC: {e}")

    # FALLBACK: Versão ainda mais simples
    try:
        print(" Gerando versão simplificada das curvas ROC...")
        plt.figure(figsize=(8, 6))

        for nome, y_proba in zip(modelos, [y_proba_base, y_proba_profundo, y_proba_wide_deep]):
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{nome} (AUC={roc_auc:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('FPR')
        plt.ylabel('TPR')
        plt.title('Curvas ROC')
        plt.legend()
        plt.grid(True, alpha=0.2)

        # Salvar sem tight_layout
        plt.savefig(os.path.join(pasta_dl, 'curvas_roc.png'), dpi=300, bbox_inches='tight')
        plt.close('all')
        print(" Versão simplificada salva como 'curvas_roc.png'")

    except Exception as e2:
        print(f" Falha também no fallback: {e2}")

# Ensemble dos Modelos

# Média das probabilidades
y_proba_ensemble = (y_proba_base + y_proba_profundo + y_proba_wide_deep) / 3
y_pred_ensemble = (y_proba_ensemble > 0.5).astype(int)

print("\nMétricas do Ensemble (média das probabilidades):")
print(f"  Acurácia: {accuracy_score(y_test, y_pred_ensemble):.4f}")
print(f"  Precisão: {precision_score(y_test, y_pred_ensemble):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_ensemble):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_ensemble):.4f}")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_ensemble):.4f}")

# Validação Cruzada com K - Fold
def criar_modelo_kfold(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    return model


# Preparar dados para K-Fold
X_all_scaled = scaler.fit_transform(X)  # Refit com todos os dados
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_all_scaled)):
    print(f"\nTreinando Fold {fold + 1}/5...")

    X_train_fold = X_all_scaled[train_idx]
    y_train_fold = y[train_idx]
    X_val_fold = X_all_scaled[val_idx]
    y_val_fold = y[val_idx]

    # Calcular pesos para classe
    n_neg_fold = np.sum(y_train_fold == 0)
    n_pos_fold = np.sum(y_train_fold == 1)
    peso_pos_fold = n_neg_fold / n_pos_fold
    class_weight_fold = {0: 1.0, 1: peso_pos_fold}

    #  OTIMIZAÇÃO: tf.data com prefetch dentro do K-Fold
    fold_train_ds = (tf.data.Dataset
                     .from_tensor_slices((X_train_fold, y_train_fold))
                     .shuffle(1024, seed=fold)
                     .batch(BATCH_SIZE)
                     .prefetch(tf.data.AUTOTUNE))
    fold_val_ds = (tf.data.Dataset
                   .from_tensor_slices((X_val_fold, y_val_fold))
                   .batch(BATCH_SIZE)
                   .prefetch(tf.data.AUTOTUNE))

    model_fold = criar_modelo_kfold(X_all_scaled.shape[1])
    model_fold.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', AUC(name='auc')]
    )

    history_fold = model_fold.fit(
        fold_train_ds,
        validation_data=fold_val_ds,
        epochs=50,
        callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
        class_weight=class_weight_fold,
        verbose=0
    )

    val_auc = max(history_fold.history['val_auc'])
    fold_scores.append(val_auc)
    print(f"  Fold {fold + 1} - AUC de validação: {val_auc:.4f}")

    #  OTIMIZAÇÃO: deleta modelo do fold e limpa sessão Keras a cada iteração
    del model_fold, history_fold, fold_train_ds, fold_val_ds
    keras.backend.clear_session()
    gc.collect()

print(f"\nResultados da Validação Cruzada:")
print(f"  AUC médio: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}")

# Salvar o Melhor Modelo e Scaler

# Salvar o melhor modelo baseado no F1-Score
if melhor_modelo_nome == 'Base':
    melhor_modelo = modelo_base
elif melhor_modelo_nome == 'Profundo':
    melhor_modelo = modelo_profundo
else:
    melhor_modelo = modelo_wide_deep

# Salvar modelo no formato nativo do Keras (.keras)
melhor_modelo.save(os.path.join(pasta_dl, 'melhor_modelo.keras'))
print(f" Melhor modelo salvo: {os.path.join(pasta_dl, 'melhor_modelo.keras')}")

# Salvar scaler e configurações
joblib.dump(scaler, os.path.join(pasta_dl, 'scaler.pkl'))
joblib.dump(features, os.path.join(pasta_dl, 'features.pkl'))
joblib.dump(le_dia, os.path.join(pasta_dl, 'label_encoder_dia.pkl'))

print(f" Scaler salvo: {os.path.join(pasta_dl, 'scaler.pkl')}")
print(f" Features salvas: {os.path.join(pasta_dl, 'features.pkl')}")
print(f" Label encoder salvo: {os.path.join(pasta_dl, 'label_encoder_dia.pkl')}")

# Função para Previsão de Novos Dados
def prever_novos_usuarios(modelo, scaler, features, novos_dados):
    """
    Função para fazer previsões em novos dados

    Args:
        modelo: Modelo treinado
        scaler: Scaler ajustado
        features: Lista de features
        novos_dados: DataFrame com os novos dados

    Returns:
        DataFrame com probabilidades e previsões
    """
    # Pré-processar novos dados
    novos_dados = novos_dados.copy()

    # Codificar dia da semana
    if 'most_ads_day' in novos_dados.columns:
        novos_dados['most_ads_day_encoded'] = le_dia.transform(novos_dados['most_ads_day'])

    # Criar features
    novos_dados['log_total_ads'] = np.log1p(novos_dados['total_ads'])
    novos_dados['ads_por_hora'] = novos_dados['total_ads'] / (novos_dados['most_ads_hour'] + 1)
    novos_dados['hora_seno'] = np.sin(2 * np.pi * novos_dados['most_ads_hour'] / 24)
    novos_dados['hora_cosseno'] = np.cos(2 * np.pi * novos_dados['most_ads_hour'] / 24)

    # Selecionar features
    X_novo = novos_dados[features].values

    # Padronizar
    X_novo_scaled = scaler.transform(X_novo)

    # Fazer previsões
    probabilidades = modelo.predict(X_novo_scaled)
    previsoes = (probabilidades > 0.5).astype(int)

    resultados = novos_dados.copy()
    resultados['probabilidade_conversao'] = probabilidades
    resultados['previsao_conversao'] = previsoes

    return resultados


# Exemplo de uso com dados de teste
print("\nExemplo de previsão para novos usuários (dados de teste):")
novos_exemplos = df.iloc[:5].copy()
resultados_exemplo = prever_novos_usuarios(melhor_modelo, scaler, features, novos_exemplos)
print(resultados_exemplo[['user_id', 'total_ads', 'most_ads_day',
                          'probabilidade_conversao', 'previsao_conversao']].to_string())

# Relatório
relatorio_final = f"""
RELATÓRIO COMPLETO - MODELOS DE DEEP LEARNING

1. CONFIGURAÇÃO DO AMBIENTE:
   - TensorFlow: {tf.__version__}
   - Keras: {keras.__version__}
   - GPU disponível: {'Sim' if gpus else 'Não'}
   - Número de GPUs: {len(gpus) if gpus else 0}

2. DADOS UTILIZADOS:
   - Total de registros: {len(df)}
   - Features utilizadas: {len(features)}
   - Features: {features}
   - Divisão dos dados:
     * Treino: {X_train_scaled.shape[0]} amostras
     * Validação: {X_val_scaled.shape[0]} amostras
     * Teste: {X_test_scaled.shape[0]} amostras

3. ARQUITETURAS IMPLEMENTADAS:
   A. Modelo Base:
      - 3 camadas densas com regularização L2
      - Batch Normalization
      - Dropout (0.3)
      - Total de parâmetros: {modelo_base.count_params():,}

   B. Modelo Profundo:
      - 5 camadas densas com conexões residuais
      - Batch Normalization
      - Dropout progressivo
      - Total de parâmetros: {modelo_profundo.count_params():,}

   C. Modelo Wide & Deep:
      - Combinação de path linear e não linear
      - 4 camadas densas
      - Total de parâmetros: {modelo_wide_deep.count_params():,}

4. DESEMPENHO DOS MODELOS (CONJUNTO DE TESTE):
"""
for modelo in modelos:
    linha = df_comparacao.loc[modelo]
    relatorio_final += f"\n   {modelo}:"
    for metrica, valor in linha.items():
        relatorio_final += f"\n     - {metrica}: {valor:.4f}"

relatorio_final += f"""

5. MELHOR MODELO:
   - Modelo: {melhor_modelo_nome}
   - F1-Score: {df_comparacao.loc[melhor_modelo_nome, 'F1-Score']:.4f}
   - AUC-ROC: {df_comparacao.loc[melhor_modelo_nome, 'AUC']:.4f}

6. ENSEMBLE:
   - F1-Score do ensemble: {f1_score(y_test, y_pred_ensemble):.4f}
   - AUC-ROC do ensemble: {roc_auc_score(y_test, y_proba_ensemble):.4f}
   - O ensemble {'supera' if f1_score(y_test, y_pred_ensemble) > df_comparacao.loc[melhor_modelo_nome, 'F1-Score'] else 'não supera'} o melhor modelo individual

7. VALIDAÇÃO CRUZADA (5-fold):
   - AUC médio: {np.mean(fold_scores):.4f}
   - Desvio padrão: {np.std(fold_scores):.4f}
   - Intervalo de confiança: [{np.mean(fold_scores) - 2 * np.std(fold_scores):.4f}, {np.mean(fold_scores) + 2 * np.std(fold_scores):.4f}]

8. ARQUIVOS GERADOS NA PASTA '{pasta_dl}':
   - modelos_treinados/
     * modelo_base.keras
     * modelo_profundo.keras
     * modelo_wide_deep.keras
     * melhor_modelo.keras
     * saved_model/ (formato TensorFlow Serving)

   - preprocessamento/
     * scaler.pkl
     * features.pkl
     * label_encoder_dia.pkl

   - resultados/
     * curvas_treinamento.png
     * comparacao_metricas.png
     * matrizes_confusao.png
     * curvas_roc.png
     * comparacao_modelos.csv

9. FUNÇÃO DE PREVISÃO DISPONÍVEL:
   - prever_novos_usuarios(modelo, scaler, features, novos_dados)
   - Retorna DataFrame com probabilidades e previsões

10. RECOMENDAÇÕES PARA PRODUÇÃO:
    - Utilizar o modelo {melhor_modelo_nome} para inferência
    - Considerar ensemble para maior robustez
    - Monitorar drift dos dados e re-treinar periodicamente
    - Implementar validação contínua das previsões
"""

print(relatorio_final)

# Salvar relatório
with open(os.path.join(pasta_dl, 'relatorio_ML.txt'), 'w', encoding='utf-8') as f:
    f.write(relatorio_final)

print(f"\n Análise de Deep Learning concluída!")
print(f" Todos os modelos e resultados salvos na pasta: '{pasta_dl}'")