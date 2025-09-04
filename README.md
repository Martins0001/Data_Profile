# Projeto - Predição de Fechamento de Vendas (Call Center)

## 🚀 Como rodar
1. Crie e ative um ambiente virtual (opcional):
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # macOS/Linux: source venv/bin/activate
   ```

2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

3. Treine o modelo:
   ```bash
   python treino_modelo.py
   ```

4. Rode o app Streamlit:
   ```bash
   streamlit run app_streamlit.py
   ```

## 📊 O que o projeto faz
- Treina um modelo para prever se uma venda ficará **Pago/Ativo** com base em Produto, Banco, Valor, Espécie, Estado, Vendedor, Origem e Parcelas.
- Avalia com **Curva ROC**.
- Permite simular novas vendas no app.

## 🛡️ Privacidade
- Informações pessoais (CPF, Nome, Telefone) **não** entram no modelo.
