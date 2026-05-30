import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Sweet-Shop Basket Analytics", layout="wide")
st.title("🍩 Haldiram-Style Sweet & Chaat Basket Analytics Engine")
st.markdown("### Algorithmic Mining of Customer Purchase Bundles & Cross-Selling Associations")

# 1. GENERATE RELEVANT SINGLE-LOCATION TRANSACTION LEDGER
@st.cache_data
def generate_transaction_data():
    np.random.seed(42)
    n_transactions = 500
    
    # All items sold under one roof in a premium Indian sweet/chaat shop
    items = ['Gulab Jamun', 'Rasgulla', 'Kaju Katli', 'Samosa', 'Dhokla', 'Aloo Tikki Chaat', 'Masala Chai', 'Lassi']
    
    data = []
    for t_id in range(1, n_transactions + 1):
        coin = np.random.rand()
        
        if coin < 0.35: # The "Evening Chaat & Tea" Combo
            basket = list(np.random.choice(['Samosa', 'Aloo Tikki Chaat', 'Masala Chai'], size=np.random.randint(2, 4), replace=False))
        elif coin < 0.65: # The "Premium Gifting Celebration" Sweet Combo
            basket = list(np.random.choice(['Kaju Katli', 'Gulab Jamun', 'Rasgulla'], size=np.random.randint(2, 4), replace=False))
        elif coin < 0.85: # The "Quick Street Snack" Combo
            basket = list(np.random.choice(['Dhokla', 'Samosa', 'Lassi'], size=np.random.randint(1, 4), replace=False))
        else: # Random impulse single-item purchases
            basket = list(np.random.choice(items, size=np.random.randint(1, 3), replace=False))
            
        for item in basket:
            data.append([f"TXN_{1000+t_id}", item])
            
    return pd.DataFrame(data, columns=['Transaction_ID', 'Item'])

df_txns = generate_transaction_data()

# 2. TRANSFORM DATA TO ONE-HOT ENCODED MATRIX FOR APRIORI
basket_matrix = df_txns.groupby(['Transaction_ID', 'Item'])['Item'].count().unstack().reset_index().fillna(0).set_index('Transaction_ID')
basket_matrix = basket_matrix.map(lambda x: 1 if x > 0 else 0)

# 3. SIDEBAR ALGORITHMIC CONTROLS
st.sidebar.header("🎛️ Association Rule Constraints")
min_support = st.sidebar.slider("Minimum Support Threshold (Popularity)", 0.05, 0.40, 0.10, step=0.01)
min_confidence = st.sidebar.slider("Minimum Confidence Threshold (Certainty)", 0.10, 0.90, 0.30, step=0.05)

# 4. RUN APRIORI ALGORITHM
frequent_itemsets = apriori(basket_matrix, min_support=min_support, use_colnames=True)

if not frequent_itemsets.empty:
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    # Clean up table formats for presentation
    if not rules.empty:
        rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].round(3)
        rules = rules.sort_values(by='lift', ascending=False)
    else:
        rules = pd.DataFrame()
else:
    rules = pd.DataFrame()

# 5. KPI SCORECARDS
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Total Bills Audited", len(basket_matrix))
kpi2.metric("Menu Menu Items (SKUs)", len(basket_matrix.columns))
kpi3.metric("Discovered Association Rules", len(rules))

st.markdown("---")

# 6. DASHBOARD VISUALIZATIONS
tab1, tab2 = st.tabs(["📊 Discovered Rules & Cross-Sell Matrix", "📋 Raw Billing Records"])

with tab1:
    if not rules.empty:
        st.subheader("Algorithmic Cross-Selling Recommendations")
        st.write("These bundles represent high-probability patterns found directly on billing receipts.")
        st.dataframe(rules, use_container_width=True)
        
        # Interactive Scatter Plot mapping the rules
        fig = px.scatter(
            rules, x="support", y="confidence", size="lift", color="lift",
            hover_data=["antecedents", "consequents"],
            title="Association Rules Space Map (Size & Color determined by Lift Rule Strength)",
            color_continuous_scale="Plasma"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No association rules found at this threshold combination. Try lowering Minimum Support or Confidence in the sidebar.")

with tab2:
    st.subheader("Store Transaction Receipt Log")
    st.dataframe(df_txns, use_container_width=True)