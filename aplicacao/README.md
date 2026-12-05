# Evasão escolar — TCC

Análise dos microdados do Saeb 2023 para estudantes do ensino médio público do estado de São Paulo. O repositório reúne o texto do TCC, os experimentos e um demonstrador offline para Windows.

## Experimentar o aplicativo

1. [Baixe o pacote para Windows](dist/EvasaoEscolar-Windows.zip?raw=1).
2. Extraia **a pasta inteira** do ZIP.
3. Abra `EvasaoEscolar.exe`, responda às 15 perguntas e selecione **Avaliar**.

Não é necessário instalar Python nem acessar a internet. O aplicativo não grava respostas e não contém os microdados do Saeb.

**O que o resultado mede:** associação estatística com o grupo de estudantes que declarou *já ter abandonado* a escola alguma vez. A questão `TX_RESP_Q20` do Saeb 2023 fornece esse rótulo. O resultado **não é uma previsão validada de abandono futuro** e não deve determinar sozinho decisões sobre um aluno.

## Como funciona

O treino lê `TS_ALUNO_34EM.csv` diretamente do ZIP original do Saeb, seleciona escolas públicas de São Paulo e utiliza 307.132 registros com resposta válida ao alvo. A [regressão logística](app/treinar.py) usa 15 variáveis categóricas, ponderação das classes e calibração em escolas separadas do treino. Na execução, o aplicativo lê apenas [modelo.json](app/modelo.json), com as alternativas e os coeficientes aprendidos. A [interface](app/aplicacao.py) é montada a partir desse arquivo; o [cálculo](app/inferencia.py) usa somente a biblioteca padrão do Python.

Na avaliação reservada, com 61.427 registros de escolas não usadas no treino nem na calibração, a sensibilidade foi 52,7% e a precisão foi 17,4%. Essas métricas se referem ao histórico declarado, sob o limiar escolhido por F2. A interface exibe o percentual contínuo, sem rotular o estudante como alto ou baixo risco.

## Reproduzir o treino

O ZIP original dos microdados **não é versionado**. Para treinar de novo, tenha o arquivo `microdados_saeb_2023.zip` com `DADOS/TS_ALUNO_34EM.csv` e `DICIONÁRIO/Dicionario_Saeb_2023.xlsx`, instale os pacotes de `app/requirements-treino.txt` e execute:

```powershell
python app/gerar_campos.py --zip "caminho\microdados_saeb_2023.zip"
python app/treinar.py --zip "caminho\microdados_saeb_2023.zip" --saida app/modelo.json
```

O demonstrador usa uma execução própria da regressão logística baseada no experimento de `balanceamento_classes/`. Suas métricas não são diretamente comparáveis às tabelas do TCC que usam outros modelos e divisões dos dados.
