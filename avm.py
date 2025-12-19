import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import numpy as np

st.set_page_config(page_title="EDA Dashboard", layout="wide")
st.title("Proiect")

#1: Incarcare si filtrare
st.sidebar.header("Configurare si Filtre")
uploaded_file = st.file_uploader("Incarca un fisier CSV", type=["csv"])

if uploaded_file is not None:
    try:
        # Citire fisier
        df = pd.read_csv(uploaded_file)
        
        st.success(f"Fisierul '{uploaded_file.name}' a fost incarcat corect!")
        
        st.subheader("1. Previzualizare Date (Primele 10 randuri)")
        st.dataframe(df.head(10))

        # Identificare tipuri coloane
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Filtrare dinamica in Sidebar
        st.sidebar.subheader("Filtrare Date")
        filtered_df = df.copy()

        # Slidere pentru coloane numerice
        for col in num_cols:
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            if min_val != max_val:
                val_range = st.sidebar.slider(f"Filtru {col}", min_val, max_val, (min_val, max_val))
                filtered_df = filtered_df[(filtered_df[col] >= val_range[0]) & (filtered_df[col] <= val_range[1])]

        # Multiselect pentru coloane categorice
        for col in cat_cols:
            unique_vals = df[col].unique().tolist()
            selected = st.sidebar.multiselect(f"Filtru {col}", unique_vals, default=unique_vals)
            filtered_df = filtered_df[filtered_df[col].isin(selected)]

        st.info(f"Randuri initiale: {df.shape[0]} | Randuri dupa filtrare: {filtered_df.shape[0]}")
        st.write("### Dataset Filtrat:")
        st.dataframe(filtered_df)

        # --- CERINTA 2: Structura si Statistici ---
        st.divider()
        st.header("2. Structura Datasetului si Valori Lipsa")
        
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Dimensiuni:**", df.shape)
            st.write("**Tipuri de date per coloana:**")
            st.write(df.dtypes.astype(str))
        
        with c2:
            null_count = df.isnull().sum()
            null_pct = (null_count / len(df)) * 100
            null_df = pd.DataFrame({'Valori Lipsa': null_count, 'Procent (%)': null_pct})
            st.write("**Analiza Valori Lipsa:**")
            st.dataframe(null_df)

        if null_count.sum() > 0:
            st.write("### Vizualizare Valori Lipsa")
            # Grafic pentru vizualizarea valorilor lipsa
            fig_null = px.bar(null_df, y='Valori Lipsa', title="Distributia valorilor lipsa")
            st.plotly_chart(fig_null, use_container_width=True)

        st.write("### Statistici Descriptive (Numerice):")
        st.write(df.describe())

        # --- CERINTA 3: Analiza Univariata (Numerice) ---
        st.divider()
        st.header("3. Analiza Detaliata Coloane Numerice")
        if num_cols:
            selected_num = st.selectbox("Selecteaza coloana numerica:", num_cols)
            
            bins_val = st.slider("Numar de bins (Histograma):", 10, 100, 30)
            
            col_a, col_b = st.columns(2)
            with col_a:
                fig_h = px.histogram(filtered_df, x=selected_num, nbins=bins_val, title=f"Distributie {selected_num}")
                st.plotly_chart(fig_h)
            with col_b:
                fig_b = px.box(filtered_df, y=selected_num, title=f"Box Plot {selected_num}")
                st.plotly_chart(fig_b)

            # Calcul si afisare indicatori statistici
            m1, m2, m3 = st.columns(3)
            m1.metric("Medie", f"{filtered_df[selected_num].mean():.2f}")
            m2.metric("Mediana", f"{filtered_df[selected_num].median():.2f}")
            m3.metric("Deviatie Standard", f"{filtered_df[selected_num].std():.2f}")

        # --- CERINTA 4: Analiza Univariata (Categorice) ---
        st.divider()
        st.header("4. Analiza Coloane Categorice")
        if cat_cols:
            selected_cat = st.selectbox("Selecteaza coloana categorica:", cat_cols)
            
            # Pregatire date frecvente
            freq_df = filtered_df[selected_cat].value_counts().reset_index()
            freq_df.columns = [selected_cat, 'Frecventa Absoluta']
            freq_df['Procent (%)'] = (freq_df['Frecventa Absoluta'] / len(filtered_df)) * 100

            # Count plot
            fig_cat = px.bar(freq_df, x=selected_cat, y='Frecventa Absoluta', text_auto='.2s',
                            title=f"Frecventa: {selected_cat}")
            st.plotly_chart(fig_cat)
            st.write(freq_df)
        else:
            st.warning("Nu exista coloane categorice detectate.")

        # --- CERINTA 5: Corelatii si Outlieri ---
        st.divider()
        st.header("5. Corelatii si Detectie Outlieri")
        
        if len(num_cols) >= 2:
            st.subheader("Matrice Corelatie (Heatmap)")
            corr_matrix = filtered_df[num_cols].corr()
            fig_heat, ax_heat = plt.subplots()
            sns.heatmap(corr_matrix, annot=True, cmap='RdBu', ax=ax_heat)
            st.pyplot(fig_heat)

            st.subheader("Scatter Plot Personalizat")
            sc1, sc2 = st.columns(2)
            var_x = sc1.selectbox("Axa X:", num_cols, index=0)
            var_y = sc2.selectbox("Axa Y:", num_cols, index=1 if len(num_cols)>1 else 0)
            
            fig_scat = px.scatter(filtered_df, x=var_x, y=var_y, trendline="ols", 
                                title=f"Corelatie: {var_x} vs {var_y}")
            st.plotly_chart(fig_scat)
            st.write(f"**Coeficient Pearson:** {filtered_df[var_x].corr(filtered_df[var_y]):.4f}")

        # Detectie Outlieri metoda IQR
        st.subheader("Detectare Outlieri (Metoda IQR)")
        outlier_summary = []
        for col in num_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            
            outs = df[(df[col] < low) | (df[col] > high)]
            outlier_summary.append({
                "Coloana": col,
                "Nr Outlieri": len(outs),
                "Procent": f"{(len(outs)/len(df))*100:.2f}%"
            })
        
        st.table(pd.DataFrame(outlier_summary))

    except Exception as e:
        st.error(f"Eroare procesare: {e}")
else:
    st.info("Salut! Te rugam sa incarci un fisier CSV sau Excel din meniul din stanga.")