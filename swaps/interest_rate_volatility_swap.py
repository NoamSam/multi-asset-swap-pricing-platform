import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

def load_curve_data(curve_file):
    """Load curve data from CSV file"""
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        file_path = os.path.join(base_dir, "ressources", "futurs", curve_file)
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            return df.sort_values('date')
        else:
            st.error(f"Curve file not found: {curve_file}")
            return None
    except Exception as e:
        st.error(f"Error loading {curve_file}: {e}")
        return None

def calculate_realized_volatility(df, window_days=30, annualize=True):
    """Calculate realized volatility of rate changes"""
    if df is None or len(df) < 2:
        return pd.DataFrame()
    
    # Calculate daily rate changes
    df_sorted = df.sort_values('date')
    df_sorted['rate_change'] = df_sorted['rate'].diff()
    df_sorted['log_return'] = np.log(df_sorted['rate'] / df_sorted['rate'].shift(1))
    
    # Calculate rolling volatility
    df_sorted['realized_vol_rate_change'] = df_sorted['rate_change'].rolling(window=window_days).std()
    df_sorted['realized_vol_log_return'] = df_sorted['log_return'].rolling(window=window_days).std()
    
    if annualize:
        # Annualize volatility (assuming 252 trading days per year)
        df_sorted['realized_vol_rate_change'] *= np.sqrt(252)
        df_sorted['realized_vol_log_return'] *= np.sqrt(252)
    
    # Convert to basis points for rate changes
    df_sorted['realized_vol_rate_change_bps'] = df_sorted['realized_vol_rate_change'] * 100
    df_sorted['realized_vol_log_return_pct'] = df_sorted['realized_vol_log_return'] * 100
    
    return df_sorted.dropna()

def calculate_volatility_swap_payoff(notional, strike_vol, realized_vol, vega_notional=10000):
    """Calculate volatility swap payoff"""
    # Volatility difference in percentage points
    vol_diff = realized_vol - strike_vol
    
    # Payoff = Vega Notional × (Realized Vol - Strike Vol)
    payoff = vega_notional * vol_diff
    
    return {
        'vol_difference': vol_diff,
        'payoff': payoff,
        'payoff_per_million': payoff * (notional / 1_000_000)
    }

def interpolate_rate(df, target_date):
    """Interpolate rate for a specific date"""
    if df is None or df.empty:
        return 0.03
    
    target_date = pd.to_datetime(target_date)
    
    if target_date <= df['date'].iloc[0]:
        return df['rate'].iloc[0] / 100
    
    if target_date >= df['date'].iloc[-1]:
        return df['rate'].iloc[-1] / 100
    
    idx = df['date'].searchsorted(target_date)
    if idx == 0:
        return df['rate'].iloc[0] / 100
    
    date1, rate1 = df['date'].iloc[idx-1], df['rate'].iloc[idx-1]
    date2, rate2 = df['date'].iloc[idx], df['rate'].iloc[idx]
    
    weight = (target_date - date1) / (date2 - date1)
    interpolated_rate = rate1 + weight * (rate2 - rate1)
    
    return interpolated_rate / 100

def plot_volatility_analysis(ois_df, volatility_df, selected_date):
    """Plot OIS rates and volatility analysis"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date
    start_plot = selected_date - timedelta(days=180)
    end_plot = selected_date + timedelta(days=30)
    
    if ois_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR', color='blue', linewidth=2)
            ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax1.set_title('OIS EUR Rate Evolution')
            ax1.set_ylabel('Rate (%)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
    
    # Realized volatility (rate changes)
    if not volatility_df.empty:
        vol_filtered = volatility_df[(volatility_df['date'] >= start_plot) & (volatility_df['date'] <= end_plot)]
        if not vol_filtered.empty:
            ax2.plot(vol_filtered['date'], vol_filtered['realized_vol_rate_change_bps'], 
                    label='30D Realized Vol (Rate Changes)', color='red', linewidth=2)
            ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax2.set_title('Realized Volatility (Rate Changes)')
            ax2.set_ylabel('Volatility (bps, annualized)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    # Daily rate changes
    if not volatility_df.empty:
        vol_filtered = volatility_df[(volatility_df['date'] >= start_plot) & (volatility_df['date'] <= end_plot)]
        if not vol_filtered.empty:
            ax3.plot(vol_filtered['date'], vol_filtered['rate_change'] * 100, 
                    label='Daily Rate Changes', color='purple', linewidth=1, alpha=0.7)
            ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax3.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax3.set_title('Daily Rate Changes')
            ax3.set_ylabel('Rate Change (bps)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Volatility distribution
    if not volatility_df.empty:
        recent_vol = volatility_df['realized_vol_rate_change_bps'].dropna()
        if len(recent_vol) > 10:
            ax4.hist(recent_vol, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax4.axvline(x=recent_vol.mean(), color='red', linestyle='--', 
                       label=f'Mean: {recent_vol.mean():.1f} bps')
            ax4.set_title('Volatility Distribution')
            ax4.set_xlabel('Realized Volatility (bps)')
            ax4.set_ylabel('Frequency')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_volatility_term_structure(volatility_df, selected_date):
    """Plot volatility term structure for different windows"""
    if volatility_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No volatility data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Calculate volatilities for different windows
    windows = [5, 10, 20, 30, 60, 90]
    vol_term_structure = []
    
    for window in windows:
        vol_data = calculate_realized_volatility(volatility_df, window_days=window, annualize=True)
        if not vol_data.empty:
            # Get the volatility closest to selected date
            vol_on_date = vol_data[vol_data['date'] <= selected_date]
            if not vol_on_date.empty:
                latest_vol = vol_on_date.iloc[-1]['realized_vol_rate_change_bps']
                vol_term_structure.append({'window': window, 'volatility': latest_vol})
    
    if vol_term_structure:
        term_df = pd.DataFrame(vol_term_structure)
        ax1.plot(term_df['window'], term_df['volatility'], 'o-', 
                color='blue', linewidth=2, markersize=6)
        ax1.set_title(f'Volatility Term Structure (as of {selected_date.strftime("%Y-%m-%d")})')
        ax1.set_xlabel('Window (Days)')
        ax1.set_ylabel('Realized Volatility (bps, annualized)')
        ax1.grid(True, alpha=0.3)
        
        # Add annotations
        for _, row in term_df.iterrows():
            ax1.annotate(f'{row["volatility"]:.1f}', 
                        (row['window'], row['volatility']),
                        textcoords="offset points", xytext=(0,10), ha='center')
    
    # Volatility over time for multiple windows
    recent_data = volatility_df[volatility_df['date'] >= selected_date - timedelta(days=120)]
    
    for window in [10, 30, 60]:
        vol_data = calculate_realized_volatility(recent_data, window_days=window, annualize=True)
        if not vol_data.empty:
            ax2.plot(vol_data['date'], vol_data['realized_vol_rate_change_bps'], 
                    label=f'{window}D Vol', linewidth=2)
    
    ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
    ax2.set_title('Realized Volatility Evolution (Multiple Windows)')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Realized Volatility (bps, annualized)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Interest Rate Volatility Swap")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch volatility positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("Fixed Volatility vs Realized Volatility")
    else:
        st.subheader("OIS EUR - Realized Volatility")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Volatility Swap Parameters")
        
        # Contract details
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Volatility inputs - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            fixed_volatility = st.number_input("Fixed Volatility (%)", value=15.0, step=0.1) / 100
        else:
            # For par rate, show disabled field (would need par calculation implementation)
            st.number_input("Fixed Volatility (%)", value=15.0, step=0.1, disabled=True,
                           help="Par volatility calculation not yet implemented")
            fixed_volatility = 0.15

        # Vega Notional input
        vega_notional = st.number_input("Vega Notional (€/vol point)", value=10_000, step=1_000)
        
        # Strike Volatility input
        strike_volatility = st.number_input("Strike Volatility (bps)", value=50.0, step=1.0)
        
        # Volatility calculation parameters
        st.subheader("Volatility Calculation")
        volatility_window = st.number_input("Volatility Window (Days)", value=30, min_value=5, max_value=252, step=1)
        
        st.markdown("---")
        
        # Date selection
        st.subheader("Valuation Date")
        if ois_df is not None:
            min_date = ois_df['date'].min().date()
            max_date = ois_df['date'].max().date()
            
            selected_date = st.date_input(
                "Select valuation date",
                value=max_date - timedelta(days=60),
                min_value=min_date + timedelta(days=volatility_window),
                max_value=max_date
            )
        else:
            selected_date = datetime.now().date()
        
        selected_datetime = pd.to_datetime(selected_date)
        
        st.markdown("---")
        st.subheader("Market Data Status")
        if ois_df is not None:
            st.success(f"✅ OIS EUR: {len(ois_df)} points")
            st.write(f"📅 Period: {ois_df['date'].min().strftime('%Y-%m-%d')} to {ois_df['date'].max().strftime('%Y-%m-%d')}")
        else:
            st.error("❌ OIS EUR data not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Volatility Analysis & Swap Valuation")
        
        if ois_df is not None:
            # Calculate realized volatility
            volatility_df = calculate_realized_volatility(ois_df, window_days=volatility_window, annualize=True)
            
            if not volatility_df.empty:
                # Get realized volatility on selected date
                vol_on_date = volatility_df[volatility_df['date'] <= selected_datetime]
                
                if not vol_on_date.empty:
                    latest_vol_data = vol_on_date.iloc[-1]
                    realized_vol = latest_vol_data['realized_vol_rate_change_bps']
                    current_ois_rate = latest_vol_data['rate']
                    
                    # Calculate volatility swap payoff
                    swap_result = calculate_volatility_swap_payoff(
                        notional, strike_volatility, realized_vol, vega_notional
                    )
                    
                    # Create metrics
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        st.metric("Current OIS Rate", f"{current_ois_rate:.3f}%")
                    with metric_col2:
                        st.metric("Realized Volatility", f"{realized_vol:.1f} bps", 
                                 f"{volatility_window}D window")
                    with metric_col3:
                        st.metric("Strike Volatility", f"{strike_volatility:.1f} bps")
                    
                    # Volatility swap valuation
                    st.subheader("Volatility Swap Valuation")
                    val_col1, val_col2, val_col3 = st.columns(3)
                    with val_col1:
                        st.metric("Volatility Difference", f"{swap_result['vol_difference']:+.1f} bps",
                                 "Realized - Strike")
                    with val_col2:
                        st.metric("Payoff (Base)", f"€{swap_result['payoff']:,.2f}",
                                 f"Vega: €{vega_notional:,}/bps")
                    with val_col3:
                        payoff_value = swap_result['payoff_per_million']
                        if swap_direction:
                            payoff_value = -payoff_value  # Reverse the payoff
                        
                        if payoff_value > 0:
                            st.metric("Total P&L", f"€{payoff_value:,.2f}", "Positive (Gain)")
                        else:
                            st.metric("Total P&L", f"€{payoff_value:,.2f}", "Negative (Loss)")

                    # Volatility statistics
                    st.subheader("Volatility Statistics")
                    stats_col1, stats_col2 = st.columns(2)
                    
                    with stats_col1:
                        recent_vols = vol_on_date.tail(30)['realized_vol_rate_change_bps']
                        if len(recent_vols) > 1:
                            st.write(f"**Mean (30D):** {recent_vols.mean():.1f} bps")
                            st.write(f"**Std Dev (30D):** {recent_vols.std():.1f} bps")
                            st.write(f"**Min (30D):** {recent_vols.min():.1f} bps")
                            st.write(f"**Max (30D):** {recent_vols.max():.1f} bps")
                    
                    with stats_col2:
                        st.write(f"**Current Rate:** {current_ois_rate:.3f}%")
                        st.write(f"**Volatility Window:** {volatility_window} days")
                        st.write(f"**Annualized:** Yes (252 trading days)")
                        st.write(f"**Valuation Date:** {selected_date}")
                    
                    # Contract Summary
                    st.subheader("Contract Summary")
                    summary_col1, summary_col2 = st.columns(2)
                    with summary_col1:
                        st.write(f"**Notional:** €{notional:,}")
                        st.write(f"**Vega Notional:** €{vega_notional:,} per volatility point")
                        st.write(f"**Strike Volatility:** {strike_volatility:.1f} bps")
                    with summary_col2:
                        st.write(f"**Position:** Long Volatility")
                        st.write(f"**Underlying:** OIS EUR rates")
                        st.write(f"**Payoff:** Linear in volatility difference")
                    
                    # Risk scenarios
                    st.subheader("Scenario Analysis")
                    scenarios = [realized_vol - 20, realized_vol - 10, realized_vol, realized_vol + 10, realized_vol + 20]
                    scenario_results = []
                    
                    for scenario_vol in scenarios:
                        scenario_result = calculate_volatility_swap_payoff(
                            notional, strike_volatility, scenario_vol, vega_notional
                        )
                        scenario_results.append({
                            'Volatility (bps)': f"{scenario_vol:.1f}",
                            'Vol Diff (bps)': f"{scenario_result['vol_difference']:+.1f}",
                            'P&L (€)': f"{scenario_result['payoff_per_million']:,.0f}"
                        })
                    
                    scenario_df = pd.DataFrame(scenario_results)
                    st.dataframe(scenario_df, use_container_width=True)
                    
                else:
                    st.error("No volatility data available for selected date")
            else:
                st.error("Cannot calculate volatility - insufficient data")
        else:
            st.error("Cannot perform analysis without OIS curve data")
    
    with col2:
        # Volatility Analysis Charts
        if ois_df is not None:
            volatility_df = calculate_realized_volatility(ois_df, window_days=volatility_window, annualize=True)
            
            if not volatility_df.empty:
                # Main volatility analysis
                fig_vol = plot_volatility_analysis(ois_df, volatility_df, selected_datetime)
                st.pyplot(fig_vol)
                
                # Term structure analysis
                fig_term = plot_volatility_term_structure(ois_df, selected_datetime)
                st.pyplot(fig_term)
                
                # Volatility data table
                with st.expander("Volatility Data"):
                    display_vol_df = volatility_df.tail(20).copy()
                    display_vol_df['date'] = display_vol_df['date'].dt.strftime('%Y-%m-%d')
                    display_vol_df = display_vol_df[['date', 'rate', 'rate_change', 'realized_vol_rate_change_bps']].copy()
                    display_vol_df['rate'] = display_vol_df['rate'].apply(lambda x: f"{x:.4f}%")
                    display_vol_df['rate_change'] = display_vol_df['rate_change'].apply(lambda x: f"{x*100:+.2f} bps")
                    display_vol_df['realized_vol_rate_change_bps'] = display_vol_df['realized_vol_rate_change_bps'].apply(lambda x: f"{x:.1f} bps")
                    display_vol_df.columns = ['Date', 'OIS Rate', 'Daily Change', f'{volatility_window}D Realized Vol']
                    st.dataframe(display_vol_df, use_container_width=True)
            else:
                st.info("Volatility charts will appear when data is available")
        else:
            st.info("Charts will appear when OIS data is loaded")
    
    # Information section
    with st.expander("About Interest Rate Volatility Swaps"):
        st.markdown("""
        ### Interest Rate Volatility Swap
        
        A volatility swap allows investors to trade the realized volatility of interest rates against a fixed strike.
        
        **Structure:**
        - **Long Volatility:** Receive realized volatility, pay strike volatility
        - **Short Volatility:** Pay realized volatility, receive strike volatility
        - **Payoff:** Vega Notional × (Realized Vol - Strike Vol)
        
        **Key Concepts:**
        
        **Realized Volatility:**
        - Calculated from historical rate changes over a specified window
        - Annualized using square root of time scaling
        - Expressed in basis points for interest rates
        
        **Vega Notional:**
        - Euro amount per volatility point (1 bp of volatility)
        - Determines the sensitivity to volatility changes
        - Linear payoff structure
        
        **OIS EUR as Underlying:**
        - Based on overnight index swap rates
        - Lower volatility than term rates like EURIBOR
        - Reflects central bank policy expectations
        
        **Volatility Calculation:**
        - Rolling window approach (e.g., 30 days)
        - Daily rate changes: Δr = r(t) - r(t-1)
        - Standard deviation of rate changes
        - Annualized: σ_annual = σ_daily × √252
        
        **Market Applications:**
        - **Hedging:** Protect against rate volatility changes
        - **Speculation:** Take directional views on volatility
        - **Portfolio Management:** Diversification through volatility exposure
        - **Central Bank Policy:** Trade around policy announcement volatility
        
        **Risk Factors:**
        - **Volatility Risk:** Primary exposure to rate volatility changes
        - **Window Risk:** Choice of volatility calculation window
        - **Path Dependency:** Sensitive to the path of rate changes
        - **Model Risk:** Volatility calculation methodology
        
        **Comparison with Options:**
        - **Pure Volatility:** No delta exposure to underlying rate level
        - **Linear Payoff:** Unlike convex option payoffs
        - **No Time Decay:** No theta component
        - **Direct Vol Trading:** Trade volatility directly, not implied vol
        """)
