from flask import Flask, render_template, request
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)

if not os.path.exists('static'):
    os.makedirs('static')

# Load model dan data
try:
    kmeans = joblib.load('model/kmeans_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
except:
    print("Error: Pastikan model/kmeans_model.pkl dan model/scaler.pkl sudah ada!")

CLUSTER_INFO = {
    0: {"name": "Sultan", "desc": "Gaji Tinggi, Belanja Tinggi", "color": "#000"},
    1: {"name": "Hemat", "desc": "Gaji Tinggi, Belanja Rendah", "color": "#555"},
    2: {"name": "Standard", "desc": "Gaji Sedang, Belanja Sedang", "color": "#888"},
    3: {"name": "Low Profile", "desc": "Gaji Rendah, Belanja Rendah", "color": "#AAA"},
    4: {"name": "Impulsif", "desc": "Gaji Rendah, Belanja Tinggi", "color": "#CCC"}
}

def get_analysis_results():
    df = pd.read_csv('dataset/store_customers.csv')
    X = df[['Annual Income (k$)', 'Spending Score (1-100)', 'Age']].dropna()
    
    # Clustering logic
    X_cluster = X[['Annual Income (k$)', 'Spending Score (1-100)']]
    X_scaled = scaler.transform(X_cluster)
    X['Cluster'] = kmeans.predict(X_scaled)
    
    plt.style.use('default')
    
    # Plot 1: Scatter
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', 
                    hue='Cluster', data=X, palette='dark', s=100, edgecolor='black', ax=ax1)
    ax1.set_title('CUSTOMER SEGMENTATION MAP', fontweight='bold')
    for spine in ax1.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2)
    plt.savefig(os.path.join('static', 'scatter_plot.png'), bbox_inches='tight')
    plt.close(fig1)

    # Plot 2: Line Trend
    trend_data = X.groupby('Age')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().reset_index()
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(trend_data['Age'], trend_data['Annual Income (k$)'], label='Income', color='black', linewidth=2)
    ax2.plot(trend_data['Age'], trend_data['Spending Score (1-100)'], label='Spending', color='gray', linewidth=2, linestyle='--')
    ax2.set_title('ANNUAL TREND BY AGE', fontweight='bold')
    ax2.legend()
    for spine in ax2.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2)
    plt.savefig(os.path.join('static', 'line_plot.png'), bbox_inches='tight')
    plt.close(fig2)
    
    return X

@app.route('/', methods=['GET', 'POST'])
def index():
    data_detail = get_analysis_results()
    stats = {
        'total': len(data_detail),
        'avg_income': round(data_detail['Annual Income (k$)'].mean(), 1),
        'avg_spending': round(data_detail['Spending Score (1-100)'].mean(), 1)
    }

    sim_result = None
    if request.method == 'POST':
        income = float(request.form['income'])
        spending = float(request.form['spending'])
        scaled_input = scaler.transform([[income, spending]])
        cluster_id = kmeans.predict(scaled_input)[0]
        sim_result = {
            'income': income,
            'spending': spending,
            'info': CLUSTER_INFO[cluster_id]
        }

    table_html = data_detail[['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster']].head(10).to_html(classes='table table-brutal', index=False)

    return render_template('index.html', stats=stats, table=table_html, sim_result=sim_result)

if __name__ == '__main__':
    app.run(debug=True)