"""
Market Basket Analysis - Streamlit App (FP-Growth + Association Rules)
Features:
- Upload your transactions CSV (or use sample Groceries dataset format)
- Run FP-Growth to find frequent itemsets
- Generate association rules and interactively filter/sort them
- Visualizations: item frequency bar chart, interactive rules network (pyvis)
- Simple basket -> recommendations engine using learned rules
Author: (You) - adapt as needed
"""

import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
import plotly.express as px
import networkx as nx
from pyvis.network import Network
import tempfile
import streamlit.components.v1 as components
from io import StringIO, BytesIO

# ---------------------------
# Page config & styles
# ---------------------------
st.set_page_config(
    page_title="Market Basket Analysis (FP-Growth)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .reportview-container .main .block-container{padding-top:1rem;}
    .stButton>button {background-color:#4CAF50;color:white;}
    .big-font { font-size:18px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Helper functions (cached)
# ---------------------------
@st.cache_data
def load_sample_transactions():
    # A small synthetic sample shaped like Groceries dataset:
    sample = [
        ['whole milk', 'yogurt', 'sugar'],
        ['tropical fruit', 'whole milk', 'yogurt'],
        ['soda', 'salad', 'whole milk'],
        ['whole milk', 'bread', 'butter'],
        ['bread', 'butter', 'jam'],
        ['soda', 'chocolate', 'ice cream'],
        ['tropical fruit', 'juice'],
        ['bread', 'butter', 'milk', 'eggs'],
        ['yogurt', 'muesli'],
        ['sugar', 'tea']
    ]
    return sample

@st.cache_data
def transactions_from_groceries_csv(df):
    # Accepts dataframe like: Member_number,itemDescription
    # Groups items per transaction ID or Member_number
    if 'itemDescription' in df.columns and (('Member_number' in df.columns) or ('Date' in df.columns) or ('basket_id' in df.columns)):
        # guess grouping column
        if 'Member_number' in df.columns:
            group_col = 'Member_number'
        elif 'basket_id' in df.columns:
            group_col = 'basket_id'
        else:
            group_col = 'Date'
        transactions = df.groupby(group_col)['itemDescription'].apply(list).tolist()
        return transactions
    else:
        # Try to detect a transaction-per-row format where each row is a transaction string
        # e.g., a single column with items separated by commas
        if df.shape[1] == 1:
            col = df.columns[0]
            tx = df[col].dropna().astype(str).apply(lambda s: [i.strip() for i in s.split(',') if i.strip()!='']).tolist()
            return tx
        else:
            # try to treat each row as list across many columns
            transactions = []
            for _, row in df.iterrows():
                items = [str(x).strip() for x in row.values if pd.notnull(x) and str(x).strip()!='' and str(x).lower()!='nan']
                if items:
                    transactions.append(items)
            return transactions

@st.cache_data
def encode_transactions(transactions):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    return df, te

@st.cache_data
def run_fpgrowth(df_onehot, min_support=0.02, use_colnames=True):
    # return frequent itemsets as DataFrame
    frequent_itemsets = fpgrowth(df_onehot, min_support=min_support, use_colnames=use_colnames)
    if 'support' in frequent_itemsets.columns:
        frequent_itemsets = frequent_itemsets.sort_values(by='support', ascending=False).reset_index(drop=True)
    return frequent_itemsets

@st.cache_data
def build_rules(frequent_itemsets, metric='confidence', min_threshold=0.3):
    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    # keep readable representations
    if not rules.empty:
        rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(list(x))))
        rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(list(x))))
    return rules

def create_pyvis_network(rules_df, top_n=50, physics=True):
    net = Network(height="650px", width="100%", bgcolor="#ffffff", font_color="black", notebook=False)
    net.toggle_physics(physics)
    # Build graph with antecedent and consequent nodes
    G = nx.DiGraph()
    # We'll add edges weighted by lift or confidence
    display = rules_df.copy()
    if display.empty:
        return None
    display = display.sort_values(by='lift', ascending=False).head(top_n)
    # Create nodes and edges
    for _, row in display.iterrows():
        a = row['antecedents_str']
        c = row['consequents_str']
        weight = float(row.get('lift', 1.0))
        label = f"conf:{row['confidence']:.2f}, supp:{row['support']:.3f}, lift:{row['lift']:.2f}"
        G.add_node(a, title=f"Antecedent: {a}")
        G.add_node(c, title=f"Consequent: {c}")
        G.add_edge(a, c, weight=weight, title=label)
    # Add to pyvis
    for n, d in G.nodes(data=True):
        net.add_node(n, label=n, title=d.get('title', n), size=20)
    for u, v, d in G.edges(data=True):
        # edge width maps to weight
        w = float(d.get('weight', 1.0))
        net.add_edge(u, v, value=w, title=d.get('title', ''), arrows='to')
    return net

# ---------------------------
# Layout: sidebar controls
# ---------------------------
st.sidebar.header("Control Panel")

uploaded_file = st.sidebar.file_uploader("Upload transactions CSV (one transaction per row OR columns like Member_number,itemDescription)", type=['csv','txt'])
use_sample = st.sidebar.checkbox("Use sample built-in dataset", value=True if uploaded_file is None else False)

min_support = st.sidebar.slider("Min Support (for FP-Growth)", min_value=0.001, max_value=0.5, value=0.02, step=0.001, format="%.3f")
min_confidence = st.sidebar.slider("Min Confidence (for rules)", min_value=0.01, max_value=1.0, value=0.3, step=0.01)
metric = st.sidebar.selectbox("Rule metric (association_rules metric param)", options=['confidence', 'lift', 'support'], index=0)
max_rule_len = st.sidebar.slider("Max antecedent+consequent length (items)", min_value=1, max_value=6, value=3)

run_button = st.sidebar.button("Run Mining")

st.sidebar.markdown("---")
st.sidebar.markdown("⚡ Tips:\n- Smaller `min_support` → more itemsets, but slower\n- Use sample initially, then try your real data")

# ---------------------------
# Main UI
# ---------------------------
st.title("🛒 Market Basket Analysis — FP-Growth & Association Rules")
st.write("Interactive app to mine frequent itemsets and association rules. Use the sidebar to tune parameters.")

# Data loading
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        uploaded_file.seek(0)
        txt = uploaded_file.read().decode('utf-8')
        df = pd.read_csv(StringIO(txt), header=None)
    st.markdown("**Preview of uploaded file (first 5 rows)**")
    st.dataframe(df.head())
    transactions = transactions_from_groceries_csv(df)
    st.write(f"Detected **{len(transactions)}** transactions from the uploaded file.")
elif use_sample:
    transactions = load_sample_transactions()
    st.markdown("**Using built-in sample transactions**")
    st.write(transactions)
else:
    st.info("Upload a CSV or enable the sample dataset to start.")

# Run mining when requested
if run_button:
    with st.spinner("Encoding transactions..."):
        df_onehot, te = encode_transactions(transactions)

    # show top items by frequency
    item_support = df_onehot.sum().sort_values(ascending=False) / df_onehot.shape[0]
    item_support = item_support.reset_index().rename(columns={'index':'item','0':'support', 0:'support'})
    item_support.columns = ['item','support']
    st.subheader("Top items by support")
    st.plotly_chart(px.bar(item_support.head(30), x='item', y='support', title='Top Items (Support)'), use_container_width=True)

    # run fpgrowth
    with st.spinner("Running FP-Growth..."):
        frequent_itemsets = run_fpgrowth(df_onehot, min_support=min_support)

    st.subheader("Frequent Itemsets")
    if frequent_itemsets.empty:
        st.warning("No frequent itemsets found. Lower the min_support.")
    else:
        # Add length column
        frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))
        st.dataframe(frequent_itemsets.sort_values(['support','length'], ascending=[False, True]).reset_index(drop=True).head(100))

        # Show distribution of sizes
        size_count = frequent_itemsets['length'].value_counts().sort_index().reset_index()
        size_count.columns = ['size','count']
        st.plotly_chart(px.bar(size_count, x='size', y='count', title='Frequent Itemset Sizes'), use_container_width=True)

    # Build rules
    with st.spinner("Generating association rules..."):
        rules = build_rules(frequent_itemsets, metric=metric, min_threshold=min_confidence)

    st.subheader("Association Rules")
    if rules.empty:
        st.warning("No rules found. Try lowering min_confidence or min_support.")
    else:
        # filter by combined length
        rules['total_len'] = rules['antecedents'].apply(lambda x: len(x)) + rules['consequents'].apply(lambda x: len(x))
        rules_filtered = rules[rules['total_len'] <= max_rule_len].copy()
        rules_filtered = rules_filtered.sort_values(by=['lift','confidence','support'], ascending=[False, False, False])

        st.dataframe(rules_filtered[['antecedents_str','consequents_str','support','confidence','lift','total_len']].reset_index(drop=True).head(200))

        # Download rules as CSV
        csv = rules_filtered.to_csv(index=False).encode('utf-8')
        st.download_button("Download rules CSV", csv, file_name="association_rules.csv", mime="text/csv")

        # Network visualization
        st.subheader("Rules Network (Top rules by lift)")
        net = create_pyvis_network(rules_filtered, top_n=60, physics=True)
        if net is not None:
            tmpfile = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
            net.show(tmpfile.name)
            # read and embed
            with open(tmpfile.name, 'r', encoding='utf-8') as f:
                html = f.read()
            components.html(html, height=700, scrolling=True)
        else:
            st.info("Not enough rules to build a network.")

        # Recommendations: simple basket -> consequents
        st.subheader("Simple Recommendation (Input a basket)")
        basket_input = st.text_input("Enter items in basket (comma-separated)", value="")
        if st.button("Get Recommendations"):
            user_items = [i.strip() for i in basket_input.split(',') if i.strip()!='']
            if not user_items:
                st.info("Enter some items first.")
            else:
                # find rules where antecedents is subset of user_items
                recs = []
                for _, row in rules.iterrows():
                    if set(row['antecedents']).issubset(set(user_items)):
                        for c in row['consequents']:
                            if c not in user_items:
                                recs.append((c, row['confidence'], row['lift']))
                if recs:
                    recs_df = pd.DataFrame(recs, columns=['item','confidence','lift']).drop_duplicates().sort_values(['lift','confidence'], ascending=False)
                    st.table(recs_df.head(10))
                else:
                    st.write("No recommendations found for this basket using current rules.")

# Footer / info
st.markdown("---")
st.markdown(
    """
    **How to use:**  
    1. Upload a transactions file OR use the sample built-in list.  
    2. Tune `min_support` and `min_confidence` in the sidebar.  
    3. Click **Run Mining**.  
    4. Explore frequent itemsets, rules, network visualization and get recommendations.

    **Notes / Tips:**  
    - Input datasets vary in format; the loader tries to detect common formats (Member_number,itemDescription or one transaction per row).  
    - Lower `min_support` for large datasets but expect higher runtime and many itemsets.  
    """
)
