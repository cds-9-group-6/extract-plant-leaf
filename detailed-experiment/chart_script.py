import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Load the data
df = pd.read_csv('leaf_detection_models_comparison.csv')

# Create a scatter plot showing Speed vs Parameters with mAP@0.5 as color
# This best shows the balance of accuracy and speed
fig = px.scatter(df, 
                x='Parameters (M)', 
                y='Speed (FPS)',
                color='mAP@0.5',
                text='Model',
                title='Leaf Detection Model Performance',
                color_continuous_scale='Viridis')

# Update text positioning and formatting
fig.update_traces(textposition='top center', 
                 textfont_size=10,
                 cliponaxis=False)

# Update axis labels to meet 15 character limit
fig.update_xaxes(title_text='Parameters (M)')
fig.update_yaxes(title_text='Speed (FPS)')

# Update colorbar title
fig.update_coloraxes(colorbar_title_text='mAP@0.5')

# Add hover data to show real-time capability
fig.update_traces(
    hovertemplate='<b>%{text}</b><br>' +
                  'Parameters: %{x}M<br>' +
                  'Speed: %{y} FPS<br>' +
                  'mAP@0.5: %{marker.color:.1f}<br>' +
                  '<extra></extra>'
)

# Save as both PNG and SVG
fig.write_image('leaf_detection_chart.png')
fig.write_image('leaf_detection_chart.svg', format='svg')

print("Chart created successfully showing the balance between model complexity (parameters), speed (FPS), and accuracy (mAP@0.5)")
print(f"Models in dataset: {', '.join(df['Model'].tolist())}")
print(f"Real-time capable models: {', '.join(df[df['Real-time'] == 'Yes']['Model'].tolist())}")