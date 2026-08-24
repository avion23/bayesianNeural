# Breakout Strategy Criteria

## User's Breakout Trading Idea

Core concept: Only trade breakouts instead of training the neural network on all data to predict delayed rewards.

### What Constitutes a Breakout?

The user is considering several definitions for what qualifies as a breakout:

1. **Previous Day High/Low Breakout**
   - Price breaks above yesterday's high (bullish breakout signal)
   - Price breaks below yesterday's low (bearish breakout signal)

2. **Swing High/Low Breakout**
   - Price breaks above the most recent swing high
   - Price breaks below the most recent swing low

3. **Consolidation Pattern Breakout**
   - Price breaks out of defined ranges (rectangles, triangles, flags, pennants)
   - Breaks of support/resistance levels formed by consolidation

### Breakout Detection Methods Mentioned:

#### Method A: Horizontal Support/Resistance Lines
- Draw horizontal lines at previous period's high (resistance) and low (support)
- Bullish breakout: Price closes above previous high line
- Bearish breakout: Price closes below previous low line
- **Key Question**: What time period should be used for "previous"? (previous day, previous session, etc.)

#### Method B: Trend Line Breaks (as suggested by someone else)
- **Uptrend Line (Support)**: Connect previous swing lows
- **Downtrend Line (Resistance)**: Connect previous swing highs
- **Breakout Criteria**: Wait for multiple consecutive candles to close beyond the trend line
- **Rationale**: This filters out false breaks and confirms genuine momentum

#### Method C: Multi-Candle Confirmation
Instead of acting on single candle breaks:
- Require 2-3 consecutive candles closing beyond the breakout level
- OR require the breakout candle to close by a certain percentage beyond the level
- **Purpose**: Reduce whipsaws from brief piercings of support/resistance

### Open Questions for Investigation:

1. **Timeframe Selection**: What lookback period defines the relevant "previous" high/low?
   - Previous trading day?
   - Previous session (for intraday)?
   - Previous N periods (e.g., 20-period high/low)?

2. **Confirmation Requirements**:
   - How many consecutive candles must close beyond the level?
   - What percentage penetration qualifies as a valid break?
   - Should volume confirmation be required?

3. **False Breakout Filtering**:
   - How to distinguish genuine breakouts from false breaks?
   - What role does volume play in confirmation?
   - Should we wait for a retest of the breakout level?

4. **Market Context Considerations**:
   - Do breakouts have different success rates in trending vs ranging markets?
   - Should we avoid breakouts during major news events?
   - How does time of day affect breakout reliability?

### Implementation Approach for BNN System:

#### Data Strategy:
- Pre-process data to identify breakout periods only
- Create breakout classification labels instead of delayed regression labels
- Train model exclusively on breakout/non-breakout prediction

#### Label Definition:
For each time point, label as:
- `1` = Confirmed bullish breakout
- `-1` = Confirmed bearish breakout  
- `0` = No breakout (consolidation, false break, or uncertain)

#### Feature Engineering for Breakout Prediction:
1. **Price Position Metrics**:
   - Distance to recent high/normalized (0-1 scale where 1 = at high)
   - Distance to recent low/normalized (0-1 scale where 0 = at low)
   - Position within recent trading range

2. **Volume Analysis**:
   - Current volume / average volume ratio
   - Volume trend (increasing/decreasing)
   - Volume price correlation

3. **Momentum Indicators**:
   - Rate of change (ROC) over multiple periods
   - Moving average crossovers
   - RSI or stochastic readings

4. **Volatility Measures**:
   - ATR (Average True Range) current vs historical
   - Bollinger Band width
   - Historical volatility percentile

5. **Pattern Recognition**:
   - Candlestick patterns near support/resistance
   - Chart pattern completion flags
   - Doji or spinning tops at key levels

6. **Time-Based Factors**:
   - Time since last breakout
   - Time of day/session effects
   - Day of week tendencies

### Trading Rules Based on Confirmed Breakouts:

1. **Entry**: Enter in direction of confirmed breakout
2. **Stop Loss**: Place just beyond the breakout level (opposite side)
3. **Take Profit**: 
   - Option A: Fixed risk-reward ratio (e.g., 1:2 or 1:3)
   - Option B: Measured move (height of preceding pattern)
   - Option C: Trail with moving average or ATR-based stop
4. **Exit Conditions**:
   - Stop loss hit
   - Take profit hit
   - Reversal breakout in opposite direction
   - Time-based exit (e.g., end of session)

### Advantages of Breakout-Only Focus:

1. **Signal Clarity**: Breakouts represent distinct market regime changes
2. **Noise Reduction**: Avoids training on choppy, sideways market data
3. **Better Risk/Reward**: Breakouts often lead to sustained directional moves
4. **Market Structure Alignment**: Trades with institutional order flow patterns
5. **Simpler Validation**: Breakout success/failure is easier to quantify and backtest

### Challenges to Address:

1. **Definition Precision**: Need exact, programmable breakout definitions
2. **Sample Size Considerations**: Breakouts are less frequent than price movements
3. **False Breakout Management**: Requires robust confirmation filters
4. **Entry Timing**: Balancing early entry (more profit) vs confirmation (less false signals)
5. **Regime Dependency**: Breakout success varies by market volatility and trend strength

### Suggested Investigation Path:

1. **Define Exact Algorithms**: Programmatically implement breakout detection rules
2. **Empirical Testing**: Backtest breakout frequency and success rates on sample data
3. **Comparative Analysis**: Measure breakout prediction accuracy vs delayed reward prediction
4. **Parameter Optimization**: Find optimal confirmation parameters (candle count, volume thresholds, etc.)
5. **Integration Study**: Examine how breakout signals complement existing BNN uncertainty outputs