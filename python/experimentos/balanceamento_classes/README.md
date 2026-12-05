# Balanceamento de classes

Análise dos microdados do Saeb 2023 para escolas públicas de São Paulo. O alvo representa histórico de abandono escolar: `0` para nunca abandonou e `1` para abandonou uma ou mais vezes.

Foram comparadas cinco regressões logísticas com peso balanceado nas classes, validação cruzada agrupada por escola e limiar escolhido por F2 em validação interna.

O modelo sem idade, gênero e INSE apresentou o melhor compromisso entre desempenho e redução de disparidades. A diferença por idade permaneceu alta, portanto nenhum modelo deve ser tratado como solução final ou como previsão de abandono futuro.

## Execução

```powershell
pip install -r requirements.txt
python preparar_dados.py --entrada "TS_ALUNO_34EM.csv" --saida "saeb_sp_publica.csv.gz"
python avaliar.py --base "saeb_sp_publica.csv.gz" --microdados "TS_ALUNO_34EM.csv" --saida "resultados_execucao"
```

Os microdados não são versionados.
