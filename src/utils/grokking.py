import numpy as np
import json
import time
import logging

class PlateauDetector:
    def __init__(self, window_size=15, plateau_threshold=0.001, grok_threshold=0.01):
        self.window_size = window_size
        self.plateau_threshold = plateau_threshold
        self.grok_threshold = grok_threshold
        self.history = []
        
    def update(self, metric):
        self.history.append(metric)
        if len(self.history) > self.window_size * 2:
            self.history.pop(0)
    
    def is_plateau(self):
        if len(self.history) < self.window_size:
            return False
        recent = self.history[-self.window_size:]
        return np.std(recent) < self.plateau_threshold and len(set([round(x, 4) for x in recent])) <= 3
    
    def detect_grokking(self):
        if len(self.history) < self.window_size * 2:
            return False
        
        current_window = self.history[-self.window_size:]
        previous_window = self.history[-2*self.window_size:-self.window_size]
        
        current_mean = np.mean(current_window)
        previous_mean = np.mean(previous_window)
        improvement = current_mean - previous_mean
        
        prev_plateau = np.std(previous_window) < self.plateau_threshold
        current_improving = improvement > self.grok_threshold
        
        return prev_plateau and current_improving
    
    def get_trend(self):
        if len(self.history) < 5:
            return 0.0
        
        recent = self.history[-5:]
        x = np.arange(len(recent))
        z = np.polyfit(x, recent, 1)
        return z[0]

class GrokkingTracker:
    def __init__(self, main_task_weight=0.7, vol_task_weight=0.3):
        self.main_detector = PlateauDetector(window_size=12, plateau_threshold=0.002, grok_threshold=0.015)
        self.vol_detector = PlateauDetector(window_size=12, plateau_threshold=0.005, grok_threshold=0.02)
        self.combined_detector = PlateauDetector(window_size=10, plateau_threshold=0.003, grok_threshold=0.02)
        
        self.main_weight = main_task_weight
        self.vol_weight = vol_task_weight
        
        self.grok_events = []
        self.plateau_epochs = []
        self.last_grok_epoch = -1
        
    def update(self, epoch, main_corr, vol_corr):
        combined_fitness = main_corr * self.main_weight + vol_corr * self.vol_weight
        
        self.main_detector.update(main_corr)
        self.vol_detector.update(vol_corr)
        self.combined_detector.update(combined_fitness)
        
        main_grok = self.main_detector.detect_grokking()
        vol_grok = self.vol_detector.detect_grokking()
        combined_grok = self.combined_detector.detect_grokking()
        
        if main_grok or vol_grok or combined_grok:
            grok_event = {
                'epoch': epoch,
                'main_grok': main_grok,
                'vol_grok': vol_grok,
                'combined_grok': combined_grok,
                'main_corr': main_corr,
                'vol_corr': vol_corr,
                'combined_fitness': combined_fitness
            }
            self.grok_events.append(grok_event)
            self.last_grok_epoch = epoch
            return grok_event
        
        if self.combined_detector.is_plateau():
            if epoch not in self.plateau_epochs:
                self.plateau_epochs.append(epoch)
        
        return None
    
    def should_continue_training(self, epoch, patience_exceeded):
        if not patience_exceeded:
            return True
        
        in_plateau = self.combined_detector.is_plateau()
        recent_grok = (epoch - self.last_grok_epoch) < 25
        
        if in_plateau and not recent_grok:
            return True
            
        return False
    
    def get_status(self):
        main_trend = self.main_detector.get_trend()
        vol_trend = self.vol_detector.get_trend()
        combined_trend = self.combined_detector.get_trend()
        
        return {
            'main_plateau': self.main_detector.is_plateau(),
            'vol_plateau': self.vol_detector.is_plateau(), 
            'combined_plateau': self.combined_detector.is_plateau(),
            'main_trend': main_trend,
            'vol_trend': vol_trend,
            'combined_trend': combined_trend,
            'grok_events': len(self.grok_events),
            'plateau_epochs': len(self.plateau_epochs),
            'last_grok': self.last_grok_epoch
        }

class MultiTaskGrokkingCoordinator:
    def __init__(self, main_priority=True, grok_threshold=0.015, switch_delay=10):
        self.main_priority = main_priority
        self.grok_threshold = grok_threshold
        self.switch_delay = switch_delay
        
        self.main_grokked = False
        self.vol_grokked = False
        self.main_grok_epoch = -1
        self.vol_grok_epoch = -1
        
        self.current_phase = "main_focus"
        self.phase_history = []
        
    def update(self, epoch, main_corr, vol_corr, grok_event=None):
        if grok_event:
            if grok_event.get('main_grok', False) and not self.main_grokked:
                self.main_grokked = True
                self.main_grok_epoch = epoch
                
            if grok_event.get('vol_grok', False) and not self.vol_grokked:
                self.vol_grokked = True
                self.vol_grok_epoch = epoch
        
        old_phase = self.current_phase
        
        if not self.main_grokked and self.main_priority:
            self.current_phase = "main_focus"
        elif self.main_grokked and not self.vol_grokked:
            if epoch - self.main_grok_epoch >= self.switch_delay:
                self.current_phase = "vol_focus"
            else:
                self.current_phase = "main_focus"
        elif self.main_grokked and self.vol_grokked:
            self.current_phase = "balanced"
        else:
            self.current_phase = "balanced"
        
        if old_phase != self.current_phase:
            phase_change = {
                'epoch': epoch,
                'old_phase': old_phase,
                'new_phase': self.current_phase,
                'main_corr': main_corr,
                'vol_corr': vol_corr
            }
            self.phase_history.append(phase_change)
        
        return self.get_task_weights()
    
    def get_task_weights(self):
        if self.current_phase == "main_focus":
            return 0.8, 0.2
        elif self.current_phase == "vol_focus":
            return 0.4, 0.6
        else:
            return 0.6, 0.4
    
    def should_emphasize_task(self, task="main"):
        if task == "main":
            return self.current_phase in ["main_focus", "balanced"] and not self.main_grokked
        elif task == "vol":
            return self.current_phase in ["vol_focus", "balanced"] and not self.vol_grokked
        return False
    
    def get_status(self):
        return {
            'main_grokked': self.main_grokked,
            'vol_grokked': self.vol_grokked,
            'main_grok_epoch': self.main_grok_epoch,
            'vol_grok_epoch': self.vol_grok_epoch,
            'current_phase': self.current_phase,
            'phase_changes': len(self.phase_history),
            'tasks_weights': self.get_task_weights()
        }

class GrokkingMetricsLogger:
    def __init__(self, log_file='grokking_metrics.json'):
        self.log_file = log_file
        self.epoch_data = []
        self.grok_events = []
        self.phase_transitions = []
        self.beta_history = []
        
        self.start_time = time.time()
        
    def log_epoch(self, epoch, metrics):
        epoch_entry = {
            'epoch': epoch,
            'timestamp': time.time() - self.start_time,
            'train_loss': metrics.get('train_loss', 0),
            'train_vol_loss': metrics.get('train_vol_loss', 0),
            'val_loss': metrics.get('val_loss', 0),
            'val_vol_loss': metrics.get('val_vol_loss', 0),
            'main_correlation': metrics.get('main_correlation', 0),
            'vol_correlation': metrics.get('vol_correlation', 0),
            'combined_fitness': metrics.get('combined_fitness', 0),
            'main_precision': metrics.get('main_precision', 1.0),
            'vol_precision': metrics.get('vol_precision', 1.0),
            'beta': metrics.get('beta', 0),
            'learning_rate': metrics.get('learning_rate', 0),
            'plateau_status': metrics.get('plateau_status', {}),
            'grok_status': metrics.get('grok_status', {}),
            'task_weights': metrics.get('task_weights', (0.7, 0.3)),
            'training_phase': metrics.get('training_phase', 'balanced')
        }
        
        self.epoch_data.append(epoch_entry)
        
        self.beta_history.append({
            'epoch': epoch,
            'beta': metrics.get('beta', 0)
        })
    
    def log_grok_event(self, grok_event):
        grok_entry = {
            'timestamp': time.time() - self.start_time,
            **grok_event
        }
        self.grok_events.append(grok_entry)
        
    def log_phase_transition(self, transition):
        transition_entry = {
            'timestamp': time.time() - self.start_time,
            **transition
        }
        self.phase_transitions.append(transition_entry)
    
    def analyze_grokking_patterns(self):
        if len(self.epoch_data) < 20:
            return {}
        
        epochs = [d['epoch'] for d in self.epoch_data]
        main_corrs = [d['main_correlation'] for d in self.epoch_data]
        vol_corrs = [d['vol_correlation'] for d in self.epoch_data]
        combined_fitness = [d['combined_fitness'] for d in self.epoch_data]
        
        analysis = {
            'total_epochs': len(self.epoch_data),
            'grok_events_count': len(self.grok_events),
            'phase_transitions_count': len(self.phase_transitions),
            'initial_main_corr': main_corrs[0] if main_corrs else 0,
            'final_main_corr': main_corrs[-1] if main_corrs else 0,
            'max_main_corr': max(main_corrs) if main_corrs else 0,
            'initial_vol_corr': vol_corrs[0] if vol_corrs else 0, 
            'final_vol_corr': vol_corrs[-1] if vol_corrs else 0,
            'max_vol_corr': max(vol_corrs) if vol_corrs else 0,
            
            'initial_fitness': combined_fitness[0] if combined_fitness else 0,
            'final_fitness': combined_fitness[-1] if combined_fitness else 0,
            'max_fitness': max(combined_fitness) if combined_fitness else 0,
            'main_improvements': self._find_major_improvements(main_corrs),
            'vol_improvements': self._find_major_improvements(vol_corrs),
            'fitness_improvements': self._find_major_improvements(combined_fitness),
            'beta_progression': self._analyze_beta_schedule(),
            'plateau_periods': self._identify_plateau_periods()
        }
        
        return analysis
    
    def _find_major_improvements(self, values, threshold=0.01):
        improvements = []
        for i in range(10, len(values)):
            recent_avg = np.mean(values[i-10:i])
            current_avg = np.mean(values[i:i+5]) if i+5 < len(values) else values[i]
            
            if current_avg - recent_avg > threshold:
                improvements.append({
                    'epoch': i,
                    'improvement': current_avg - recent_avg,
                    'before': recent_avg,
                    'after': current_avg
                })
        
        return improvements
    
    def _analyze_beta_schedule(self):
        if not self.beta_history:
            return {}
            
        betas = [b['beta'] for b in self.beta_history]
        epochs = [b['epoch'] for b in self.beta_history]
        
        return {
            'initial_beta': betas[0] if betas else 0,
            'final_beta': betas[-1] if betas else 0,
            'max_beta': max(betas) if betas else 0,
            'beta_plateau_start': next((e for e, b in zip(epochs, betas) if b > max(betas) * 0.8), -1),
            'annealing_complete_epoch': next((e for e, b in zip(epochs, betas) if b > max(betas) * 0.95), -1)
        }
    
    def _identify_plateau_periods(self):
        if len(self.epoch_data) < 15:
            return []
            
        fitness_values = [d['combined_fitness'] for d in self.epoch_data]
        plateaus = []
        window = 10
        threshold = 0.002
        
        i = window
        while i < len(fitness_values) - window:
            window_std = np.std(fitness_values[i-window:i+window])
            if window_std < threshold:
                start = i
                end = i
                while end < len(fitness_values) - window and np.std(fitness_values[end-window:end+window]) < threshold:
                    end += 1
                
                plateaus.append({
                    'start_epoch': start,
                    'end_epoch': end,
                    'duration': end - start,
                    'avg_fitness': np.mean(fitness_values[start:end])
                })
                
                i = end
            else:
                i += 1
                
        return plateaus
    
    def save_logs(self):
        log_data = {
            'metadata': {
                'start_time': self.start_time,
                'end_time': time.time(),
                'duration': time.time() - self.start_time,
                'total_epochs': len(self.epoch_data)
            },
            'epoch_data': self.epoch_data,
            'grok_events': self.grok_events,
            'phase_transitions': self.phase_transitions,
            'beta_history': self.beta_history,
            'analysis': self.analyze_grokking_patterns()
        }
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(log_data, f, indent=2)
        except Exception as e:
            logging.warning(f"Could not save grokking logs: {e}")
    
    def print_summary(self):
        analysis = self.analyze_grokking_patterns()
        
        print("\n" + "="*50)
        print(" GROK SUMMARY")
        print("="*50)
        
        print(f"Epochs: {analysis.get('total_epochs', 0)}, Events: {analysis.get('grok_events_count', 0)}, Transitions: {analysis.get('phase_transitions_count', 0)}")
        
        print(f"\nPerformance:")
        print(f"  Main: {analysis.get('initial_main_corr', 0):.3f} → {analysis.get('final_main_corr', 0):.3f} (max: {analysis.get('max_main_corr', 0):.3f})")
        print(f"  Vol:  {analysis.get('initial_vol_corr', 0):.3f} → {analysis.get('final_vol_corr', 0):.3f} (max: {analysis.get('max_vol_corr', 0):.3f})")
        print(f"  Fit:  {analysis.get('initial_fitness', 0):.3f} → {analysis.get('final_fitness', 0):.3f} (max: {analysis.get('max_fitness', 0):.3f})")
        
        main_improvements = analysis.get('main_improvements', [])
        vol_improvements = analysis.get('vol_improvements', [])
        
        if main_improvements:
            print(f"\nMain improvements: {len(main_improvements)}")
            for imp in main_improvements[:2]:
                print(f"  E{imp['epoch']}: {imp['before']:.3f}→{imp['after']:.3f} (+{imp['improvement']:.3f})")
        
        if vol_improvements:
            print(f"\nVol improvements: {len(vol_improvements)}")
            for imp in vol_improvements[:2]:
                print(f"  E{imp['epoch']}: {imp['before']:.3f}→{imp['after']:.3f} (+{imp['improvement']:.3f})")
        
        plateaus = analysis.get('plateau_periods', [])
        if plateaus:
            print(f"\nPlateaus: {len(plateaus)}")
            for plateau in plateaus[:2]:
                print(f"  E{plateau['start_epoch']}-{plateau['end_epoch']} ({plateau['duration']}e, {plateau['avg_fitness']:.3f})")
        
        beta_analysis = analysis.get('beta_progression', {})
        if beta_analysis:
            print(f"\nBeta: {beta_analysis.get('initial_beta', 0):.4f}→{beta_analysis.get('final_beta', 0):.4f}, plateau@{beta_analysis.get('beta_plateau_start', -1)}")
        
        print("="*50)