import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from datetime import datetime, timedelta
import time
import random
from typing import Dict, List, Tuple
import base64
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure page
st.set_page_config(
    page_title="UAV Network Resource Scheduler",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .status-active {
        color: #10b981;
        font-weight: bold;
    }
    .status-idle {
        color: #f59e0b;
        font-weight: bold;
    }
    .status-maintenance {
        color: #ef4444;
        font-weight: bold;
    }
    .sidebar-section {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class UAVResourceScheduler:
    def __init__(self):
        self.uavs = self._initialize_uavs()
        self.tasks = self._initialize_tasks()
        self.resource_allocation = {}
        self.performance_metrics = {
            'throughput': [],
            'latency': [],
            'energy_efficiency': [],
            'timestamps': []
        }
    
    def _initialize_uavs(self) -> List[Dict]:
        """Initialize UAV fleet with random characteristics"""
        uav_types = ['Surveillance', 'Cargo', 'Communication', 'Emergency']
        statuses = ['Active', 'Idle', 'Maintenance']
        
        uavs = []
        for i in range(12):
            uav = {
                'id': f'UAV-{i+1:03d}',
                'type': random.choice(uav_types),
                'status': random.choice(statuses),
                'battery': random.randint(20, 100),
                'position': {
                    'lat': 15.3647 + random.uniform(-0.1, 0.1),  # Around Hubballi
                    'lon': 75.1240 + random.uniform(-0.1, 0.1),
                    'alt': random.randint(50, 500)
                },
                'cpu_usage': random.randint(10, 90),
                'memory_usage': random.randint(20, 80),
                'network_load': random.randint(5, 95),
                'last_maintenance': datetime.now() - timedelta(days=random.randint(1, 30))
            }
            uavs.append(uav)
        return uavs
    
    def _initialize_tasks(self) -> List[Dict]:
        """Initialize pending tasks"""
        task_types = ['Data Collection', 'Surveillance', 'Delivery', 'Network Relay']
        priorities = ['High', 'Medium', 'Low']
        
        tasks = []
        for i in range(8):
            task = {
                'id': f'TASK-{i+1:03d}',
                'type': random.choice(task_types),
                'priority': random.choice(priorities),
                'estimated_duration': random.randint(10, 120),  # minutes
                'cpu_requirement': random.randint(20, 80),
                'memory_requirement': random.randint(15, 60),
                'assigned_uav': None,
                'status': 'Pending',
                'created_at': datetime.now() - timedelta(minutes=random.randint(5, 300))
            }
            tasks.append(task)
        return tasks

    def optimize_resource_allocation(self) -> Dict:
        """AI-powered resource allocation optimization"""
        available_uavs = [uav for uav in self.uavs if uav['status'] == 'Active' and uav['battery'] > 30]
        pending_tasks = [task for task in self.tasks if task['status'] == 'Pending']
        
        allocation = {}
        
        # Sort tasks by priority
        priority_weights = {'High': 3, 'Medium': 2, 'Low': 1}
        pending_tasks.sort(key=lambda x: priority_weights[x['priority']], reverse=True)
        
        for task in pending_tasks:
            best_uav = None
            best_score = -1
            
            for uav in available_uavs:
                if uav['id'] in allocation:
                    continue
                
                # Calculate fitness score based on multiple factors
                battery_score = uav['battery'] / 100
                cpu_score = 1 - (uav['cpu_usage'] / 100)
                memory_score = 1 - (uav['memory_usage'] / 100)
                network_score = 1 - (uav['network_load'] / 100)
                
                fitness_score = (battery_score * 0.3 + cpu_score * 0.25 + 
                               memory_score * 0.25 + network_score * 0.2)
                
                if fitness_score > best_score:
                    best_score = fitness_score
                    best_uav = uav
            
            if best_uav:
                allocation[best_uav['id']] = task['id']
                task['assigned_uav'] = best_uav['id']
                task['status'] = 'Assigned'
        
        return allocation

class GroqAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        # Import Groq client
        try:
            from groq import Groq
            self.client = Groq(api_key=api_key) if api_key else None
        except ImportError:
            self.client = None
    
    def generate_response(self, prompt: str, context: str = "") -> str:
        """Generate AI response using Groq API"""
        if not self.api_key or not self.client:
            return "Please configure your Groq API key in the sidebar and ensure the 'groq' package is installed (pip install groq)."
        
        messages = [
            {"role": "system", "content": "You are an AI assistant specialized in UAV network resource scheduling and optimization. Provide concise, technical responses."},
            {"role": "user", "content": f"Context: {context}\n\nQuery: {prompt}"}
        ]
        
        try:
            completion = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                temperature=0.7,
                max_completion_tokens=1024,
                top_p=1,
                stream=False,
                stop=None
            )
            return completion.choices[0].message.content
        except Exception as e:
            return f"Error connecting to Groq API: {str(e)}"

class SerpAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://serpapi.com/search"
    
    def search(self, query: str, num_results: int = 5) -> List[Dict]:
        """Search web using SERP API"""
        if not self.api_key:
            return [{"title": "API Key Required", "snippet": "Please configure your SERP API key", "link": "#"}]
        
        params = {
            "q": query,
            "api_key": self.api_key,
            "engine": "google",
            "num": num_results,
            "hl": "en",
            "gl": "us"
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = []
                for result in data.get('organic_results', []):
                    results.append({
                        'title': result.get('title', ''),
                        'snippet': result.get('snippet', ''),
                        'link': result.get('link', '')
                    })
                return results
            else:
                return [{"title": "Search Error", "snippet": f"Error {response.status_code}", "link": "#"}]
        except Exception as e:
            return [{"title": "Connection Error", "snippet": str(e), "link": "#"}]

def main():
    # Initialize session state
    if 'scheduler' not in st.session_state:
        st.session_state.scheduler = UAVResourceScheduler()
    
    # Initialize API clients with environment variables
    if 'groq_api' not in st.session_state:
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            st.session_state.groq_api = GroqAPI(groq_key)
        else:
            st.session_state.groq_api = None
    
    if 'serp_api' not in st.session_state:
        serp_key = os.getenv('SERP_API_KEY')
        if serp_key:
            st.session_state.serp_api = SerpAPI(serp_key)
        else:
            st.session_state.serp_api = None

    # Header
    st.markdown('<h1 class="main-header">🚁 UAV Network Resource Scheduler</h1>', unsafe_allow_html=True)
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Keys
        st.subheader("API Configuration")
        groq_key = st.text_input("Groq API Key", type="password", help="Enter your Groq API key for AI assistance")
        serp_key = st.text_input("SERP API Key", type="password", help="Enter your SERP API key for web search")
        
        if groq_key:
            st.session_state.groq_api = GroqAPI(groq_key)
        if serp_key:
            st.session_state.serp_api = SerpAPI(serp_key)
        
        st.divider()
        
        # Control Panel
        st.subheader("Control Panel")
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.session_state.scheduler = UAVResourceScheduler()
            st.rerun()
        
        if st.button("🎯 Optimize Allocation", use_container_width=True):
            allocation = st.session_state.scheduler.optimize_resource_allocation()
            st.success(f"Optimized allocation for {len(allocation)} UAVs")
            st.rerun()
        
        if st.button("📊 Generate Report", use_container_width=True):
            st.info("Report generation feature will be implemented")
        
        st.divider()
        
        # System Status
        st.subheader("System Status")
        active_uavs = len([uav for uav in st.session_state.scheduler.uavs if uav['status'] == 'Active'])
        st.metric("Active UAVs", active_uavs, delta=1)
        st.metric("Pending Tasks", len([t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending']))
        st.metric("System Load", f"{random.randint(45, 85)}%")

    # Main Dashboard Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🚁 Fleet Status", "📋 Task Management", "🤖 AI Assistant", "🔍 Research"])
    
    with tab1:
        # Overview Dashboard
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_uavs = len(st.session_state.scheduler.uavs)
            st.metric("Total UAVs", total_uavs)
        
        with col2:
            active_uavs = len([uav for uav in st.session_state.scheduler.uavs if uav['status'] == 'Active'])
            st.metric("Active UAVs", active_uavs, delta=f"{(active_uavs/total_uavs)*100:.1f}%")
        
        with col3:
            pending_tasks = len([t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending'])
            st.metric("Pending Tasks", pending_tasks)
        
        with col4:
            avg_battery = np.mean([uav['battery'] for uav in st.session_state.scheduler.uavs])
            st.metric("Avg Battery", f"{avg_battery:.1f}%")
        
        st.divider()
        
        # Network Topology Map
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("UAV Network Topology")
            
            # Extract lat/lon properly and create DataFrame
            uav_map_data = []
            for uav in st.session_state.scheduler.uavs:
                uav_map_data.append({
                    'id': uav['id'],
                    'type': uav['type'],
                    'status': uav['status'],
                    'battery': uav['battery'],
                    'lat': uav['position']['lat'],
                    'lon': uav['position']['lon'],
                    'alt': uav['position']['alt']
                })
            
            uav_df = pd.DataFrame(uav_map_data)
            
            # Create the map with proper column names
            fig = px.scatter_mapbox(
                uav_df,
                lat="lat",
                lon="lon", 
                hover_name="id",
                hover_data=["type", "status", "battery"],
                color="status",
                color_discrete_map={
                    "Active": "#10b981",
                    "Idle": "#f59e0b", 
                    "Maintenance": "#ef4444"
                },
                zoom=10,
                height=500
            )
            
            fig.update_layout(
                mapbox_style="open-street-map",
                mapbox=dict(center=dict(lat=15.3647, lon=75.1240)),
                margin={"r":0,"t":0,"l":0,"b":0}
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Resource Utilization")
            
            # CPU Usage Distribution
            cpu_data = [uav['cpu_usage'] for uav in st.session_state.scheduler.uavs]
            fig_cpu = go.Figure(data=go.Histogram(x=cpu_data, nbinsx=10, name="CPU Usage"))
            fig_cpu.update_layout(title="CPU Usage Distribution", height=200, margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_cpu, use_container_width=True)
            
            # Memory Usage Distribution  
            memory_data = [uav['memory_usage'] for uav in st.session_state.scheduler.uavs]
            fig_mem = go.Figure(data=go.Histogram(x=memory_data, nbinsx=10, name="Memory Usage"))
            fig_mem.update_layout(title="Memory Usage Distribution", height=200, margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_mem, use_container_width=True)
        
        # Performance Metrics
        st.subheader("Performance Metrics")
        
        # Generate sample time series data
        timestamps = [datetime.now() - timedelta(hours=i) for i in range(24, 0, -1)]
        throughput = [random.randint(80, 120) for _ in range(24)]
        latency = [random.randint(10, 50) for _ in range(24)]
        efficiency = [random.randint(70, 95) for _ in range(24)]
        
        fig_metrics = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Network Throughput (Mbps)', 'Latency (ms)', 'Energy Efficiency (%)', 'Task Completion Rate'),
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"secondary_y": True}, {"secondary_y": True}]]
        )
        
        fig_metrics.add_trace(go.Scatter(x=timestamps, y=throughput, name="Throughput"), row=1, col=1)
        fig_metrics.add_trace(go.Scatter(x=timestamps, y=latency, name="Latency"), row=1, col=2)
        fig_metrics.add_trace(go.Scatter(x=timestamps, y=efficiency, name="Efficiency"), row=2, col=1)
        fig_metrics.add_trace(go.Scatter(x=timestamps, y=[random.randint(85, 98) for _ in range(24)], name="Completion Rate"), row=2, col=2)
        
        fig_metrics.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_metrics, use_container_width=True)
    
    with tab2:
        # Fleet Status
        st.subheader("UAV Fleet Management")
        
        # Fleet overview
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # UAV Status Table
            uav_data = []
            for uav in st.session_state.scheduler.uavs:
                uav_data.append({
                    'UAV ID': uav['id'],
                    'Type': uav['type'],
                    'Status': uav['status'],
                    'Battery': f"{uav['battery']}%",
                    'CPU Usage': f"{uav['cpu_usage']}%",
                    'Memory Usage': f"{uav['memory_usage']}%",
                    'Network Load': f"{uav['network_load']}%",
                    'Altitude': f"{uav['position']['alt']}m"
                })
            
            df_uavs = pd.DataFrame(uav_data)
            
            # Style the dataframe
            def style_status(val):
                if val == 'Active':
                    return 'background-color: #dcfce7; color: #16a34a'
                elif val == 'Idle':
                    return 'background-color: #fef3c7; color: #d97706'
                elif val == 'Maintenance':
                    return 'background-color: #fee2e2; color: #dc2626'
                return ''
            
            styled_df = df_uavs.style.applymap(style_status, subset=['Status'])
            st.dataframe(styled_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("Fleet Statistics")
            
            # Status distribution
            status_counts = {}
            for uav in st.session_state.scheduler.uavs:
                status = uav['status']
                status_counts[status] = status_counts.get(status, 0) + 1
            
            fig_status = px.pie(
                values=list(status_counts.values()),
                names=list(status_counts.keys()),
                title="UAV Status Distribution",
                color_discrete_map={
                    "Active": "#10b981",
                    "Idle": "#f59e0b", 
                    "Maintenance": "#ef4444"
                }
            )
            st.plotly_chart(fig_status, use_container_width=True)
            
            # Type distribution
            type_counts = {}
            for uav in st.session_state.scheduler.uavs:
                uav_type = uav['type']
                type_counts[uav_type] = type_counts.get(uav_type, 0) + 1
            
            fig_type = px.bar(
                x=list(type_counts.keys()),
                y=list(type_counts.values()),
                title="UAV Type Distribution"
            )
            st.plotly_chart(fig_type, use_container_width=True)
        
        # Individual UAV Details
        st.subheader("Individual UAV Monitoring")
        
        selected_uav_id = st.selectbox("Select UAV for detailed monitoring:", 
                                      [uav['id'] for uav in st.session_state.scheduler.uavs])
        
        if selected_uav_id:
            selected_uav = next(uav for uav in st.session_state.scheduler.uavs if uav['id'] == selected_uav_id)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Battery Level", f"{selected_uav['battery']}%", 
                         delta=f"{random.randint(-5, 5)}%" if selected_uav['status'] == 'Active' else "0%")
            with col2:
                st.metric("CPU Usage", f"{selected_uav['cpu_usage']}%")
            with col3:
                st.metric("Memory Usage", f"{selected_uav['memory_usage']}%")
            with col4:
                st.metric("Network Load", f"{selected_uav['network_load']}%")
            
            # Real-time monitoring chart
            if st.button(f"Start Real-time Monitoring for {selected_uav_id}"):
                chart_placeholder = st.empty()
                
                for i in range(10):
                    # Simulate real-time data
                    time_points = list(range(i+1))
                    battery_points = [selected_uav['battery'] + random.randint(-2, 1) for _ in time_points]
                    cpu_points = [selected_uav['cpu_usage'] + random.randint(-10, 10) for _ in time_points]
                    
                    fig_realtime = go.Figure()
                    fig_realtime.add_trace(go.Scatter(x=time_points, y=battery_points, name='Battery %'))
                    fig_realtime.add_trace(go.Scatter(x=time_points, y=cpu_points, name='CPU %'))
                    fig_realtime.update_layout(title=f"Real-time Metrics for {selected_uav_id}")
                    
                    chart_placeholder.plotly_chart(fig_realtime, use_container_width=True)
                    time.sleep(1)
    
    with tab3:
        # Task Management
        st.subheader("Task Queue Management")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Task queue table
            task_data = []
            for task in st.session_state.scheduler.tasks:
                task_data.append({
                    'Task ID': task['id'],
                    'Type': task['type'],
                    'Priority': task['priority'],
                    'Status': task['status'],
                    'Duration (min)': task['estimated_duration'],
                    'CPU Req': f"{task['cpu_requirement']}%",
                    'Memory Req': f"{task['memory_requirement']}%",
                    'Assigned UAV': task.get('assigned_uav', 'None'),
                    'Created': task['created_at'].strftime('%H:%M')
                })
            
            df_tasks = pd.DataFrame(task_data)
            st.dataframe(df_tasks, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("Task Statistics")
            
            # Priority distribution
            priority_counts = {}
            for task in st.session_state.scheduler.tasks:
                priority = task['priority']
                priority_counts[priority] = priority_counts.get(priority, 0) + 1
            
            fig_priority = px.pie(
                values=list(priority_counts.values()),
                names=list(priority_counts.keys()),
                title="Task Priority Distribution"
            )
            st.plotly_chart(fig_priority, use_container_width=True)
        
        # Task Assignment Interface
        st.subheader("Manual Task Assignment")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            pending_tasks = [t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending']
            if pending_tasks:
                selected_task = st.selectbox("Select Task:", [t['id'] for t in pending_tasks])
        
        with col2:
            available_uavs = [u for u in st.session_state.scheduler.uavs if u['status'] == 'Active']
            if available_uavs:
                selected_uav = st.selectbox("Select UAV:", [u['id'] for u in available_uavs])
        
        with col3:
            if st.button("Assign Task", use_container_width=True):
                if 'selected_task' in locals() and 'selected_uav' in locals():
                    # Find and update task
                    for task in st.session_state.scheduler.tasks:
                        if task['id'] == selected_task:
                            task['assigned_uav'] = selected_uav
                            task['status'] = 'Assigned'
                            break
                    st.success(f"Task {selected_task} assigned to {selected_uav}")
                    st.rerun()
        
        # Scheduling Algorithm Visualization
        st.subheader("Resource Allocation Algorithm")
        
        if st.button("Visualize Optimization Process"):
            with st.spinner("Running optimization algorithm..."):
                # Simulate optimization process
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(100):
                    progress_bar.progress(i + 1)
                    if i < 30:
                        status_text.text(f'Analyzing UAV capabilities... {i+1}%')
                    elif i < 60:
                        status_text.text(f'Evaluating task requirements... {i+1}%')
                    elif i < 90:
                        status_text.text(f'Computing optimal allocation... {i+1}%')
                    else:
                        status_text.text(f'Finalizing assignments... {i+1}%')
                    time.sleep(0.02)
                
                # Show results
                allocation = st.session_state.scheduler.optimize_resource_allocation()
                st.success(f"Optimization complete! Allocated {len(allocation)} tasks.")
                
                if allocation:
                    st.subheader("Optimized Allocation Results")
                    allocation_df = pd.DataFrame([
                        {'UAV': uav_id, 'Assigned Task': task_id} 
                        for uav_id, task_id in allocation.items()
                    ])
                    st.dataframe(allocation_df, hide_index=True)
    
    with tab4:
        # AI Assistant
        st.subheader("🤖 GenAI Resource Optimization Assistant")
        
        if not st.session_state.groq_api:
            st.warning("Please configure your Groq API key in the sidebar to use the AI assistant.")
        else:
            # Chat interface
            if "messages" not in st.session_state:
                st.session_state.messages = []
            
            # Display chat messages
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Ask about UAV resource scheduling, optimization strategies, or network management..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        # Prepare context from current system state
                        context = f"""
                        Current UAV Network Status:
                        - Total UAVs: {len(st.session_state.scheduler.uavs)}
                        - Active UAVs: {len([u for u in st.session_state.scheduler.uavs if u['status'] == 'Active'])}
                        - Pending Tasks: {len([t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending'])}
                        - Average Battery: {np.mean([u['battery'] for u in st.session_state.scheduler.uavs]):.1f}%
                        """
                        
                        response = st.session_state.groq_api.generate_response(prompt, context)
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
            
            # Quick action buttons
            st.subheader("Quick AI Recommendations")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🎯 Optimize Current Allocation", use_container_width=True):
                    if st.session_state.groq_api:
                        prompt = "Analyze the current UAV network state and provide specific recommendations for optimizing resource allocation."
                        context = f"System has {len(st.session_state.scheduler.uavs)} UAVs with {len([t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending'])} pending tasks."
                        response = st.session_state.groq_api.generate_response(prompt, context)
                        st.info(response)
            
            with col2:
                if st.button("⚡ Energy Optimization", use_container_width=True):
                    if st.session_state.groq_api:
                        low_battery_uavs = [u for u in st.session_state.scheduler.uavs if u['battery'] < 40]
                        prompt = f"We have {len(low_battery_uavs)} UAVs with low battery. Provide energy optimization strategies."
                        response = st.session_state.groq_api.generate_response(prompt)
                        st.info(response)
            
            with col3:
                if st.button("📊 Performance Analysis", use_container_width=True):
                    if st.session_state.groq_api:
                        avg_cpu = np.mean([u['cpu_usage'] for u in st.session_state.scheduler.uavs])
                        avg_memory = np.mean([u['memory_usage'] for u in st.session_state.scheduler.uavs])
                        prompt = f"Analyze UAV network performance with avg CPU: {avg_cpu:.1f}%, avg Memory: {avg_memory:.1f}%. Identify bottlenecks and improvement areas."
                        response = st.session_state.groq_api.generate_response(prompt)
                        st.info(response)
            
            # AI Insights Panel
            st.subheader("AI-Generated Insights")
            
            if st.button("🧠 Generate System Insights", use_container_width=True):
                if st.session_state.groq_api:
                    with st.spinner("Analyzing system data..."):
                        insights_prompt = """
                        Analyze the UAV network system and provide 3 key insights about:
                        1. Current system efficiency
                        2. Resource utilization patterns  
                        3. Recommendations for improvement
                        
                        Keep insights concise and actionable.
                        """
                        
                        system_context = f"""
                        System State:
                        - UAVs: {len(st.session_state.scheduler.uavs)} total
                        - Active: {len([u for u in st.session_state.scheduler.uavs if u['status'] == 'Active'])}
                        - Tasks: {len(st.session_state.scheduler.tasks)} total
                        - Pending: {len([t for t in st.session_state.scheduler.tasks if t['status'] == 'Pending'])}
                        """
                        
                        insights = st.session_state.groq_api.generate_response(insights_prompt, system_context)
                        
                        st.markdown("### 🔍 System Analysis Results")
                        st.success(insights)
    
    with tab5:
        # Research & Web Search
        st.subheader("🔍 UAV Network Research Hub")
        
        if not st.session_state.serp_api:
            st.warning("Please configure your SERP API key in the sidebar to use web search functionality.")
        else:
            # Search interface
            search_col1, search_col2 = st.columns([3, 1])
            
            with search_col1:
                search_query = st.text_input(
                    "Research Query:", 
                    placeholder="e.g., UAV resource scheduling algorithms, drone swarm optimization, 5G UAV networks"
                )
            
            with search_col2:
                search_button = st.button("🔍 Search", use_container_width=True)
            
            if search_button and search_query:
                with st.spinner("Searching the web..."):
                    results = st.session_state.serp_api.search(search_query)
                    
                    st.subheader(f"Search Results for: '{search_query}'")
                    
                    for i, result in enumerate(results):
                        with st.expander(f"📄 {result['title']}", expanded=(i == 0)):
                            st.write(result['snippet'])
                            if result['link'] != '#':
                                st.markdown(f"[Read more]({result['link']})")
            
            # Predefined research categories
            st.subheader("Research Categories")
            
            research_categories = {
                "🎯 Resource Scheduling": [
                    "UAV resource allocation algorithms",
                    "Dynamic task scheduling in drone networks",
                    "Multi-objective optimization UAV systems"
                ],
                "🌐 Network Optimization": [
                    "UAV communication network topology",
                    "5G enabled drone networks",
                    "Edge computing in UAV systems"
                ],
                "⚡ Energy Management": [
                    "UAV battery optimization strategies",
                    "Energy-efficient drone operations",
                    "Solar powered UAV systems"
                ],
                "🤖 AI/ML Applications": [
                    "Machine learning UAV path planning",
                    "AI-driven drone swarm coordination",
                    "Deep learning UAV object detection"
                ]
            }
            
            col1, col2 = st.columns(2)
            
            with col1:
                for category, queries in list(research_categories.items())[:2]:
                    st.subheader(category)
                    for query in queries:
                        if st.button(f"🔍 {query}", key=f"search_{query}", use_container_width=True):
                            if st.session_state.serp_api:
                                with st.spinner(f"Searching for {query}..."):
                                    results = st.session_state.serp_api.search(query, 3)
                                    
                                    st.subheader(f"Results: {query}")
                                    for result in results:
                                        st.write(f"**{result['title']}**")
                                        st.write(result['snippet'])
                                        if result['link'] != '#':
                                            st.markdown(f"[Read more]({result['link']})")
                                        st.divider()
            
            with col2:
                for category, queries in list(research_categories.items())[2:]:
                    st.subheader(category)
                    for query in queries:
                        if st.button(f"🔍 {query}", key=f"search_{query}", use_container_width=True):
                            if st.session_state.serp_api:
                                with st.spinner(f"Searching for {query}..."):
                                    results = st.session_state.serp_api.search(query, 3)
                                    
                                    st.subheader(f"Results: {query}")
                                    for result in results:
                                        st.write(f"**{result['title']}**")
                                        st.write(result['snippet'])
                                        if result['link'] != '#':
                                            st.markdown(f"[Read more]({result['link']})")
                                        st.divider()
            
            # Knowledge Base
            st.subheader("📚 UAV Network Knowledge Base")
            
            knowledge_topics = {
                "Basic Concepts": {
                    "UAV Network Architecture": "Understanding the hierarchical structure of UAV networks including ground stations, relay UAVs, and edge nodes.",
                    "Resource Types": "Computing resources (CPU, memory), communication resources (bandwidth, spectrum), and energy resources (battery, solar).",
                    "Scheduling Algorithms": "First-Come-First-Served (FCFS), Shortest Job First (SJF), Priority-based, and genetic algorithms for task allocation."
                },
                "Advanced Topics": {
                    "Multi-objective Optimization": "Balancing multiple objectives like energy consumption, latency, throughput, and reliability in UAV networks.",
                    "Machine Learning Integration": "Using reinforcement learning, neural networks, and predictive analytics for intelligent resource management.",
                    "5G/6G Integration": "Leveraging next-generation cellular networks for enhanced UAV connectivity and low-latency applications."
                }
            }
            
            selected_category = st.selectbox("Select Knowledge Category:", list(knowledge_topics.keys()))
            
            if selected_category:
                for topic, description in knowledge_topics[selected_category].items():
                    with st.expander(f"📖 {topic}"):
                        st.write(description)
                        if st.session_state.serp_api:
                            if st.button(f"Search for latest research on {topic}", key=f"kb_{topic}"):
                                with st.spinner(f"Finding latest research on {topic}..."):
                                    results = st.session_state.serp_api.search(f"{topic} UAV drone research 2024", 2)
                                    for result in results:
                                        st.write(f"**{result['title']}**")
                                        st.write(result['snippet'])
                                        if result['link'] != '#':
                                            st.markdown(f"[Read more]({result['link']})")
    
    # Footer with system information
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.caption(f"🕒 Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    with col2:
        st.caption("🚁 UAV Network Resource Scheduler v1.0")
    
    with col3:
        st.caption("🏢 Powered by GenAI Technology")

# Additional utility functions for enhanced functionality
def generate_sample_data():
    """Generate additional sample data for demonstration"""
    # This could be expanded to include more sophisticated data generation
    pass

def export_system_report():
    """Export system status and performance report"""
    # This could generate PDF/CSV reports of system status
    pass

def load_configuration():
    """Load system configuration from file"""
    # This could load UAV and task configurations from external files
    pass

# Run the application
if __name__ == "__main__":
    main()