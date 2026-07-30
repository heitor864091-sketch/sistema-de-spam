import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# -----------------------------------------------------------------------------
# CONFIGURAÇÃO DA PÁGINA & ESTILO CORPORATIVO
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Sistema de Detecção de Spam - Marketing Intelligence",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Estilização CSS customizada para tom empresarial
st.markdown(
    """
    <style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 5px;
    }
    .sub-header {
        font-size: 14px;
        color: #64748B;
        margin-bottom: 25px;
    }
    .status-card {
        padding: 20px;
        border-radius: 8px;
        margin-top: 15px;
        border: 1px solid #E2E8F0;
    }
    .spam-badge {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .ham-badge {
        background-color: #DCFCE7;
        color: #166534;
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# INICIALIZAÇÃO E TREINAMENTO DO MODELO TENSORFLOW (DADOS SINTÉTICOS PARA DEMO)
# -----------------------------------------------------------------------------
MAX_WORDS = 1000
MAX_LEN = 50


@st.cache_resource
def load_and_train_model():
  """Simula o carregamento e treinamento de uma rede neural simples com TensorFlow/Keras

  para validação e testes locais / produção.
  """
  # Dataset sintético em Português/Inglês para treinamento inicial
  corpus = [
      # Spam
      "Gane dinheiro rapido sem sair de casa clique no link promocao exclusiva",
      "Parabens voce foi selecionado para receber um premio em dinheiro agora",
      "Oferta imperdivel desconto exclusivo de 90% compre hoje mesmo urgente",
      "Voce ganhou um vale compras gratis confirme seus dados bancarios aqui",
      "Aumente suas vendas da noite para o dia com este metodo secreto",
      "Free offer click here to claim your cash prize immediately winner",
      "Urgent action required update your password credit card details now",
      # Não Spam (Ham / Corporativo)
      "Prezado cliente segue em anexo o relatorio trimestral de desempenho",
      "Confirmamos a reuniao de planejamento estrategico para amanha as 14h",
      "Gostaria de agendar uma conversa sobre a nova campanha de marketing",
      (
          "Apresentacao da reuniao de alinhamento disponibilizada na pasta da"
          " equipe"
      ),
      "Por favor revise o contrato de prestacao de servicos antes de assinar",
      "Obrigado pelo envio da proposta comercial ficamos no aguardo da aprovação",
      "Seguem os dados solicitados para integracao do novo sistema interno",
  ]
  labels = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]  # 1 = Spam, 0 = Legítimo

  tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
  tokenizer.fit_on_texts(corpus)

  sequences = tokenizer.texts_to_sequences(corpus)
  padded = pad_sequences(
      sequences, maxlen=MAX_LEN, padding="post", truncating="post"
  )

  # Arquitetura da Rede Neural (Embedding + GlobalAveragePooling + Dense)
  model = tf.keras.Sequential([
      tf.keras.layers.Embedding(MAX_WORDS, 16, input_length=MAX_LEN),
      tf.keras.layers.GlobalAveragePooling1D(),
      tf.keras.layers.Dense(16, activation="relu"),
      tf.keras.layers.Dense(1, activation="sigmoid"),
  ])

  model.compile(
      optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
  )
  model.fit(np.array(padded), np.array(labels), epochs=40, verbose=0)

  return tokenizer, model


tokenizer, model = load_and_train_model()

# -----------------------------------------------------------------------------
# PAINEL LATERAL (INFORMÁTICA & SUPORTE)
# -----------------------------------------------------------------------------
with st.sidebar:
  st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=60)
  st.title("Módulo de Filtro AI")
  st.markdown("**Versão:** 1.0.0 (Engenharia)")
  st.markdown("**Motor AI:** TensorFlow 2.x")
  st.markdown("---")
  st.markdown("""
    ### Diretrizes de Uso:
    1. Cole o corpo do e-mail no campo principal.
    2. Clique em **Analisar Mensagem**.
    3. Verifique a probabilidade calculada e as recomendações corporativas.
    """)
  st.info("Suporte Técnico: TI & Infraestrutura Interna")

# -----------------------------------------------------------------------------
# INTERFACE PRINCIPAL
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="main-header">Sistema de Triagem e Análise de Mensagens</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Ferramenta interna para verificação e mitigação'
    ' de e-mails indesejados (Spam)</div>',
    unsafe_allow_html=True,
)

st.subheader("Entrada de Dados")
email_text = st.text_area(
    "Corpo da Mensagem (E-mail):",
    height=180,
    placeholder="Cole aqui o conteúdo completo do e-mail que deseja validar...",
)

col1, col2 = st.columns([1, 4])
with col1:
  btn_analisar = st.button("🔍 Analisar Mensagem", type="primary")

if btn_analisar:
  if not email_text.strip():
    st.warning(
        "⚠️ Por favor, insira o texto da mensagem antes de solicitar a"
        " análise."
    )
  else:
    # Pré-processamento do texto de entrada
    seq = tokenizer.texts_to_sequences([email_text])
    padded = pad_sequences(
        seq, maxlen=MAX_LEN, padding="post", truncating="post"
    )

    # Predição com o modelo TensorFlow
    prediction_score = float(model.predict(np.array(padded), verbose=0)[0][0])
    is_spam = prediction_score >= 0.50

    st.markdown("---")
    st.subheader("Resultado da Análise")

    # Exibição do resultado
    col_res1, col_res2 = st.columns([2, 2])

    with col_res1:
      if is_spam:
        st.markdown(
            '<div class="spam-badge">🚨 MENSAGEM CLASSIFICADA COMO SPAM</div>',
            unsafe_allow_html=True,
        )
      else:
        st.markdown(
            '<div class="ham-badge">✅ MENSAGEM LEGÍTIMA (NÃO SPAM)</div>',
            unsafe_allow_html=True,
        )

    with col_res2:
      st.metric(
          label="Probabilidade de Spam",
          value=f"{prediction_score * 100:.2f}%",
      )

    # Detalhes e Recomendações
    st.write("")
    st.progress(prediction_score)

    if is_spam:
      st.error("""
            **Atenção (Recomendação Interna):**  
            Esta mensagem apresenta características típicas de Spam / Phishing.  
            - **Não** clique em links suspeitos.  
            - **Não** faça o download de anexos.  
            - Recomenda-se mover o e-mail para a caixa de lixo eletrônico.
            """)
    else:
      st.success("""
            **Mensagem Segura:**  
            A estrutura do texto atende aos padrões de mensagens corporativas/legítimas atestadas pela nossa rede neural.
            """)