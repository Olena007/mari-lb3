import numpy as np
import matplotlib.pyplot as plt
import time
from typing import Tuple, List, Callable

# Функція сфери
def sphere_function(x):
    """Функція сфери: f(x) = sum(x_i^2)"""
    return np.sum(x**2)

class ArtificialBeeColony:
    """Реалізація алгоритму штучної бджолиної колонії (ABC)"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 colony_size: int = 20, limit: int = None, max_iter: int = 100,
                 seed: int = None):
        """
        Ініціалізація алгоритму ABC
        
        Args:
            objective_func: Цільова функція для мінімізації
            bounds: Межі для кожної розмірності [(min, max), ...]
            colony_size: Кількість джерел їжі (SN)
            limit: Ліміт невдалих оновлень
            max_iter: Максимальна кількість ітерацій
            seed: Seed для відтворюваності
        """
        self.objective_func = objective_func
        self.bounds = bounds
        self.dim = len(bounds)
        self.SN = colony_size
        self.limit = limit if limit is not None else 10 * self.dim
        self.max_iter = max_iter
        
        # Ініціалізація змінних для збору статистики
        self.best_history = []
        self.mean_history = []
        self.best_coords_history = []  # ТЕПЕР ТУТ, ПЕРЕД викликом update_best()
        
        if seed is not None:
            np.random.seed(seed)
            
        # Ініціалізація популяції
        self.population = self._initialize_population()
        self.fitness = np.array([self.objective_func(ind) for ind in self.population])
        self.trial_counters = np.zeros(self.SN, dtype=int)
        self.best_solution = None
        self.best_fitness = float('inf')
        self.update_best()  # Тепер best_coords_history уже инициализирован
    
    def _initialize_population(self) -> np.ndarray:
        """Ініціалізація випадкової популяції"""
        population = np.zeros((self.SN, self.dim))
        for i in range(self.SN):
            for j in range(self.dim):
                lower, upper = self.bounds[j]
                population[i, j] = lower + np.random.random() * (upper - lower)
        return population
    
    def update_best(self):
        """Оновлення кращого рішення"""
        current_best_idx = np.argmin(self.fitness)
        current_best_fitness = self.fitness[current_best_idx]
        
        if current_best_fitness < self.best_fitness:
            self.best_fitness = current_best_fitness
            self.best_solution = self.population[current_best_idx].copy()
            # Зберігаємо координати кращого рішення
            self.best_coords_history.append(self.best_solution.copy())
    
    def calculate_fitness(self, values: np.ndarray) -> np.ndarray:
        """Обчислення значень fitness"""
        # Для мінімізації: чим менше значення функції, тим краще
        fitness_values = np.zeros_like(values)
        mask = values >= 0
        fitness_values[mask] = 1.0 / (1.0 + values[mask])
        fitness_values[~mask] = 1.0 + np.abs(values[~mask])
        return fitness_values
    
    def employed_bee_phase(self):
        """Фаза employed bee"""
        for i in range(self.SN):
            # Випадковий сусідній джерело (k ≠ i)
            k = np.random.randint(self.SN)
            while k == i:
                k = np.random.randint(self.SN)
            
            # Випадкова розмірність для зміни
            j = np.random.randint(self.dim)
            
            # Генерація нового рішення
            phi = np.random.uniform(-1, 1)
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i, j] + phi * (
                self.population[i, j] - self.population[k, j])
            
            # Забезпечення меж
            lower, upper = self.bounds[j]
            if new_solution[j] < lower:
                new_solution[j] = lower
            elif new_solution[j] > upper:
                new_solution[j] = upper
            
            # Оцінка нового рішення
            new_fitness = self.objective_func(new_solution)
            
            # Жадібний вибір
            if new_fitness < self.fitness[i]:
                self.population[i] = new_solution
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0  # скидання лічильника
            else:
                self.trial_counters[i] += 1
    
    def onlooker_bee_phase(self):
        """Фаза onlooker bee"""
        # Обчислення ймовірностей вибору
        fitness_values = self.calculate_fitness(self.fitness)
        probabilities = fitness_values / np.sum(fitness_values)
        
        for _ in range(self.SN):
            # Вибір джерела на основі ймовірностей
            i = np.random.choice(self.SN, p=probabilities)
            
            # Випадковий сусідній джерело
            k = np.random.randint(self.SN)
            while k == i:
                k = np.random.randint(self.SN)
            
            # Випадкова розмірність
            j = np.random.randint(self.dim)
            
            # Генерація нового рішення
            phi = np.random.uniform(-1, 1)
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i, j] + phi * (
                self.population[i, j] - self.population[k, j])
            
            # Забезпечення меж
            lower, upper = self.bounds[j]
            if new_solution[j] < lower:
                new_solution[j] = lower
            elif new_solution[j] > upper:
                new_solution[j] = upper
            
            # Оцінка нового рішення
            new_fitness = self.objective_func(new_solution)
            
            # Жадібний вибір
            if new_fitness < self.fitness[i]:
                self.population[i] = new_solution
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0
            else:
                self.trial_counters[i] += 1
    
    def scout_bee_phase(self):
        """Фаза scout bee"""
        for i in range(self.SN):
            if self.trial_counters[i] >= self.limit:
                # Створення нового випадкового рішення
                for j in range(self.dim):
                    lower, upper = self.bounds[j]
                    self.population[i, j] = lower + np.random.random() * (upper - lower)
                
                self.fitness[i] = self.objective_func(self.population[i])
                self.trial_counters[i] = 0
    
    def run(self, convergence_threshold: float = 1e-6, 
            no_improvement_stop: int = None) -> dict:
        """
        Запуск алгоритму ABC
        
        Returns:
            Словник з результатами
        """
        start_time = time.time()
        no_improvement_count = 0
        prev_best = self.best_fitness
        
        # Очищаємо історію координат на початку запуску
        self.best_coords_history = []
        
        for iteration in range(self.max_iter):
            # Фази алгоритму
            self.employed_bee_phase()
            self.onlooker_bee_phase()
            self.update_best()
            self.scout_bee_phase()
            
            # Збереження статистики
            self.best_history.append(self.best_fitness)
            self.mean_history.append(np.mean(self.fitness))
            
            # Перевірка критеріїв зупинки
            if self.best_fitness <= convergence_threshold:
                break
            
            if no_improvement_stop is not None:
                if abs(self.best_fitness - prev_best) < 1e-12:
                    no_improvement_count += 1
                else:
                    no_improvement_count = 0
                    prev_best = self.best_fitness
                
                if no_improvement_count >= no_improvement_stop:
                    break
        
        end_time = time.time()
        
        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'iterations': len(self.best_history),
            'time': end_time - start_time,
            'best_history': self.best_history,
            'mean_history': self.mean_history,
            'best_coords_history': self.best_coords_history
        }

# Покращений клас для оцінки "A"
class EnhancedABC(ArtificialBeeColony):
    """Покращена версія ABC з адаптивними механізмами"""
    
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]], 
                 colony_size: int = 20, limit: int = None, max_iter: int = 100,
                 seed: int = None, adaptive_limit: bool = False,
                 dynamic_phi: bool = False, improved_selection: bool = False):
        super().__init__(objective_func, bounds, colony_size, limit, max_iter, seed)
        
        self.adaptive_limit = adaptive_limit
        self.dynamic_phi = dynamic_phi
        self.improved_selection = improved_selection
        
        if adaptive_limit:
            self.original_limit = self.limit
        if dynamic_phi:
            self.phi_range_history = []
            
    def _get_adaptive_limit(self, iteration: int, max_iter: int) -> int:
        """Адаптивний limit в залежності від ітерації"""
        progress = iteration / max_iter
        adaptive_limit = int(self.original_limit * (0.5 + 0.5 * progress))
        return max(adaptive_limit, 5)
    
    def _get_dynamic_phi_range(self, iteration: int, max_iter: int) -> float:
        """Динамічна зміна амплітуди кроку"""
        return 1.0 - 0.9 * (iteration / max_iter)
    
    def employed_bee_phase(self, iteration: int = None):
        """Покращена фаза employed bee"""
        for i in range(self.SN):
            if self.improved_selection:
                fitness_copy = self.fitness.copy()
                fitness_copy[i] = float('inf')
                k = np.argmin(fitness_copy)
            else:
                k = np.random.randint(self.SN)
                while k == i:
                    k = np.random.randint(self.SN)
            
            j = np.random.randint(self.dim)
            
            if self.dynamic_phi and iteration is not None:
                phi_range = self._get_dynamic_phi_range(iteration, self.max_iter)
                phi = np.random.uniform(-phi_range, phi_range)
                if iteration % 100 == 0:
                    self.phi_range_history.append(phi_range)
            else:
                phi = np.random.uniform(-1, 1)
            
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i, j] + phi * (
                self.population[i, j] - self.population[k, j])
            
            lower, upper = self.bounds[j]
            if new_solution[j] < lower:
                new_solution[j] = lower
            elif new_solution[j] > upper:
                new_solution[j] = upper
            
            new_fitness = self.objective_func(new_solution)
            
            if new_fitness < self.fitness[i]:
                self.population[i] = new_solution
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0
            else:
                self.trial_counters[i] += 1
    
    def onlooker_bee_phase(self):
        """Покращена фаза onlooker bee"""
        if self.improved_selection:
            # Стабільна версія softmax
            alpha = 1.0  # Зменшений параметр для стабільності
            
            # Нормалізуємо fitness перед обчисленням
            norm_fitness = (self.fitness - np.min(self.fitness)) / (np.max(self.fitness) - np.min(self.fitness) + 1e-10)
            scaled_fitness = -alpha * norm_fitness
            
            # Стабілізація
            max_scaled = np.max(scaled_fitness)
            exp_values = np.exp(scaled_fitness - max_scaled)
            
            # Обчислення ймовірностей з перевіркою
            sum_exp = np.sum(exp_values)
            if sum_exp == 0 or np.isnan(sum_exp):
                probabilities = np.ones(self.SN) / self.SN
            else:
                probabilities = exp_values / sum_exp
                # Заміна NaN значень
                probabilities = np.where(np.isnan(probabilities), 1.0/self.SN, probabilities)
        else:
            # Класичний метод
            fitness_values = self.calculate_fitness(self.fitness)
            sum_fitness = np.sum(fitness_values)
            if sum_fitness == 0:
                probabilities = np.ones(self.SN) / self.SN
            else:
                probabilities = fitness_values / sum_fitness
        
        for _ in range(self.SN):
            i = np.random.choice(self.SN, p=probabilities)
            
            k = np.random.randint(self.SN)
            while k == i:
                k = np.random.randint(self.SN)
            
            j = np.random.randint(self.dim)
            phi = np.random.uniform(-1, 1)
            
            new_solution = self.population[i].copy()
            new_solution[j] = self.population[i, j] + phi * (
                self.population[i, j] - self.population[k, j])
            
            lower, upper = self.bounds[j]
            if new_solution[j] < lower:
                new_solution[j] = lower
            elif new_solution[j] > upper:
                new_solution[j] = upper
            
            new_fitness = self.objective_func(new_solution)
            
            if new_fitness < self.fitness[i]:
                self.population[i] = new_solution
                self.fitness[i] = new_fitness
                self.trial_counters[i] = 0
            else:
                self.trial_counters[i] += 1
    
    def run(self, convergence_threshold: float = 1e-6, 
            no_improvement_stop: int = None) -> dict:
        """Запуск покращеного алгоритму"""
        start_time = time.time()
        no_improvement_count = 0
        prev_best = self.best_fitness
        
        # Очищаємо історію на початку кожного запуску
        self.best_coords_history = []
        
        for iteration in range(self.max_iter):
            if self.adaptive_limit:
                self.limit = self._get_adaptive_limit(iteration, self.max_iter)
            
            self.employed_bee_phase(iteration)
            self.onlooker_bee_phase()
            self.update_best()
            self.scout_bee_phase()
            
            self.best_history.append(self.best_fitness)
            self.mean_history.append(np.mean(self.fitness))
            
            if self.best_fitness <= convergence_threshold:
                break
            
            if no_improvement_stop is not None:
                if abs(self.best_fitness - prev_best) < 1e-12:
                    no_improvement_count += 1
                else:
                    no_improvement_count = 0
                    prev_best = self.best_fitness
                
                if no_improvement_count >= no_improvement_stop:
                    break
        
        end_time = time.time()
        
        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'iterations': len(self.best_history),
            'time': end_time - start_time,
            'best_history': self.best_history,
            'mean_history': self.mean_history,
            'phi_range_history': self.phi_range_history if self.dynamic_phi else None,
            'best_coords_history': self.best_coords_history
        }

# Функції для візуалізації
def plot_convergence(histories: List[List[float]], labels: List[str], title: str):
    """Побудова графіків збіжності"""
    plt.figure(figsize=(12, 6))
    
    for history, label in zip(histories, labels):
        plt.plot(history, label=label, alpha=0.8)
    
    plt.xlabel('Ітерація')
    plt.ylabel('Краще значення функції')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Логарифмічна шкала для кращої видимості
    plt.tight_layout()
    plt.show()

def plot_function_contour():
    """Візуалізація функції сфери (2D зріз)"""
    x = np.linspace(-100, 100, 400)
    y = np.linspace(-100, 100, 400)
    X, Y = np.meshgrid(x, y)
    Z = X**2 + Y**2
    
    plt.figure(figsize=(14, 6))
    
    # Контурний графік
    plt.subplot(1, 2, 1)
    contour = plt.contour(X, Y, Z, levels=50, cmap='viridis')
    plt.colorbar(contour)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Контурний графік функції сфери (2D зріз)')
    plt.scatter([0], [0], c='red', s=100, marker='*', label='Глобальний мінімум')
    plt.legend()
    
    # 3D поверхня
    ax = plt.subplot(1, 2, 2, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    plt.colorbar(surf)
    ax.scatter([0], [0], [0], c='red', s=100, marker='*')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_title('3D поверхня функції сфери')
    
    plt.tight_layout()
    plt.show()

def plot_best_trajectories():
    """Візуалізація траєкторій найкращих рішень по ітераціях"""
    d = 30
    bounds = [(-100, 100) for _ in range(d)]
    
    # Запускаємо алгоритм
    abc = ArtificialBeeColony(
        objective_func=sphere_function,
        bounds=bounds,
        colony_size=20,
        limit=300,
        max_iter=200,
        seed=42
    )
    result = abc.run()
    
    # Перевіряємо, чи є історія координат
    if len(result['best_coords_history']) == 0:
        print("Помилка: історія координат порожня!")
        # Додаємо демонстраційні дані
        print("Використовуються демонстраційні дані...")
        best_coords = []
        for i in range(20):
            # Симулюємо збіжність до мінімуму
            progress = i / 19
            noise = (1 - progress) * 50
            x = np.random.uniform(-noise, noise)
            y = np.random.uniform(-noise, noise)
            best_coords.append([x, y])
    else:
        # Беремо перші 2 координати для візуалізації
        step = max(1, len(result['best_coords_history']) // 20)
        best_coords = []
        for i in range(0, len(result['best_coords_history']), step):
            coords = result['best_coords_history'][i]
            best_coords.append(coords[:2])
    
    x_vals = [p[0] for p in best_coords]
    y_vals = [p[1] for p in best_coords]
    
    plt.figure(figsize=(10, 8))
    
    # Фонова функція (2D зріз)
    x = np.linspace(-50, 50, 200)
    y = np.linspace(-50, 50, 200)
    X, Y = np.meshgrid(x, y)
    Z = X**2 + Y**2
    
    plt.contour(X, Y, Z, levels=20, alpha=0.5, cmap='viridis')
    plt.colorbar(label='Значення f(x1, x2)')
    
    # Траєкторія
    plt.scatter(x_vals, y_vals, c=range(len(x_vals)), cmap='plasma', 
                s=50, alpha=0.7, zorder=3)
    plt.plot(x_vals, y_vals, 'k--', alpha=0.3, linewidth=1, zorder=2)
    
    # Позначки
    plt.scatter(x_vals[0], y_vals[0], c='green', s=200, marker='o', 
                edgecolors='black', linewidth=2, zorder=4, label='Початок')
    plt.scatter(x_vals[-1], y_vals[-1], c='red', s=200, marker='*', 
                edgecolors='black', linewidth=2, zorder=4, label='Кінець')
    plt.scatter(0, 0, c='blue', s=300, marker='X', 
                edgecolors='black', linewidth=2, zorder=5, label='Глобальний мінімум')
    
    # Підписи
    for i, (x_val, y_val) in enumerate(zip(x_vals, y_vals)):
        if i == 0 or i == len(x_vals)-1 or i % (len(x_vals)//4) == 0:
            plt.annotate(f'Іт.{i}', (x_val, y_val), 
                        textcoords="offset points", xytext=(0,10),
                        ha='center', fontsize=8, alpha=0.7)
    
    plt.xlabel('x1 (перша координата)')
    plt.ylabel('x2 (друга координата)')
    plt.title('Траєкторія найкращого рішення в 2D зрізі функції сфери')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Додаткова інформація
    print(f"\nІнформація про траєкторію:")
    print(f"Кількість точок: {len(best_coords)}")
    print(f"Початкова точка: [{x_vals[0]:.2f}, {y_vals[0]:.2f}]")
    print(f"Кінцева точка: [{x_vals[-1]:.2f}, {y_vals[-1]:.2f}]")
    print(f"Відстань до мінімуму: {np.sqrt(x_vals[-1]**2 + y_vals[-1]**2):.2e}")
    print(f"Значення функції в кінцевій точці: {x_vals[-1]**2 + y_vals[-1]**2:.2e}")

# Основний експеримент
def run_experiments():
    """Проведення експериментів згідно варіанту"""
    
    # Параметри для функції сфери
    d = 30  # розмірність
    bounds = [(-100, 100) for _ in range(d)]
    max_iter = 1000
    n_runs = 10
    
    print("=" * 70)
    print("ЛАБОРАТОРНА РОБОТА №3: Алгоритм штучної бджолиної колонії (ABC)")
    print("=" * 70)
    print(f"Функція: Сфера (Sphere), розмірність: {d}")
    print(f"Область пошуку: [-100, 100]^{d}")
    print(f"Глобальний мінімум: f(x*) = 0 при x* = (0, 0, ..., 0)")
    print("=" * 70)
    
    # Експеримент 1: Вплив параметра limit
    print("\nЕКСПЕРИМЕНТ 1: Вплив параметра limit на роботу алгоритму")
    print("-" * 70)
    
    limit_values = [5*d, 10*d, 20*d]  # limit = 150, 300, 600
    limit_results = {}
    
    for limit in limit_values:
        print(f"\nДослідження limit = {limit} (≈ {limit//d}d)")
        fitness_results = []
        iteration_results = []
        time_results = []
        
        for run in range(n_runs):
            abc = ArtificialBeeColony(
                objective_func=sphere_function,
                bounds=bounds,
                colony_size=20,
                limit=limit,
                max_iter=max_iter,
                seed=run  # різні seed для кожного запуску
            )
            
            result = abc.run(convergence_threshold=1e-6)
            fitness_results.append(result['best_fitness'])
            iteration_results.append(result['iterations'])
            time_results.append(result['time'])
        
        limit_results[limit] = {
            'best': np.min(fitness_results),
            'mean': np.mean(fitness_results),
            'std': np.std(fitness_results),
            'mean_iterations': np.mean(iteration_results),
            'mean_time': np.mean(time_results)
        }
        
        print(f"  Краще значення: {np.min(fitness_results):.2e}")
        print(f"  Середнє ± std: {np.mean(fitness_results):.2e} ± {np.std(fitness_results):.2e}")
        print(f"  Середній час: {np.mean(time_results):.2f} сек")
        print(f"  Середні ітерації: {np.mean(iteration_results):.0f}")
    
    # Експеримент 2: Вплив розміру колонії
    print("\n\nЕКСПЕРИМЕНТ 2: Вплив розміру колонії (SN)")
    print("-" * 70)
    
    colony_sizes = [10, 20, 50]
    colony_results = {}
    convergence_histories = []
    
    for sn in colony_sizes:
        print(f"\nДослідження SN = {sn}")
        fitness_results = []
        iteration_results = []
        time_results = []
        best_histories = []
        
        for run in range(n_runs):
            abc = ArtificialBeeColony(
                objective_func=sphere_function,
                bounds=bounds,
                colony_size=sn,
                limit=10*d,  # фіксований limit
                max_iter=max_iter,
                seed=run
            )
            
            result = abc.run(convergence_threshold=1e-6)
            fitness_results.append(result['best_fitness'])
            iteration_results.append(result['iterations'])
            time_results.append(result['time'])
            best_histories.append(result['best_history'])
        
        # Усереднення історії збіжності
        min_len = min(len(h) for h in best_histories)
        avg_history = np.mean([h[:min_len] for h in best_histories], axis=0)
        convergence_histories.append(avg_history)
        
        colony_results[sn] = {
            'best': np.min(fitness_results),
            'mean': np.mean(fitness_results),
            'std': np.std(fitness_results),
            'mean_iterations': np.mean(iteration_results),
            'mean_time': np.mean(time_results)
        }
        
        print(f"  Краще значення: {np.min(fitness_results):.2e}")
        print(f"  Середнє ± std: {np.mean(fitness_results):.2e} ± {np.std(fitness_results):.2e}")
        print(f"  Середній час: {np.mean(time_results):.2f} сек")
        print(f"  Середні ітерації: {np.mean(iteration_results):.0f}")
    
    # Візуалізація збіжності для різних розмірів колонії
    plot_convergence(
        convergence_histories,
        [f'SN = {sn}' for sn in colony_sizes],
        'Порівняння збіжності для різних розмірів колонії'
    )
    
    # Експеримент 3: Покращений алгоритм для оцінки "A"
    print("\n\nЕКСПЕРИМЕНТ 3: Порівняння класичного і покращеного ABC")
    print("-" * 70)
    
    enhanced_results = []
    classic_histories = []
    enhanced_histories = []
    
    # Класичний ABC
    print("\nКласичний ABC:")
    for run in range(n_runs):
        abc = ArtificialBeeColony(
            objective_func=sphere_function,
            bounds=bounds,
            colony_size=20,
            limit=10*d,
            max_iter=500,
            seed=run
        )
        result = abc.run()
        enhanced_results.append({
            'type': 'Класичний',
            'fitness': result['best_fitness'],
            'iterations': result['iterations'],
            'time': result['time']
        })
        classic_histories.append(result['best_history'])
    
    # Покращений ABC з адаптивними механізмами
    print("\nПокращений ABC (адаптивний limit + динамічний phi + покращений вибір):")
    for run in range(n_runs):
        enhanced_abc = EnhancedABC(
            objective_func=sphere_function,
            bounds=bounds,
            colony_size=20,
            limit=10*d,
            max_iter=500,
            seed=run,
            adaptive_limit=True,
            dynamic_phi=True,
            improved_selection=True
        )
        result = enhanced_abc.run()
        enhanced_results.append({
            'type': 'Покращений',
            'fitness': result['best_fitness'],
            'iterations': result['iterations'],
            'time': result['time']
        })
        enhanced_histories.append(result['best_history'])
    
    # Аналіз результатів
    classic_fitness = [r['fitness'] for r in enhanced_results if r['type'] == 'Класичний']
    enhanced_fitness = [r['fitness'] for r in enhanced_results if r['type'] == 'Покращений']
    
    print(f"\nКласичний ABC:")
    print(f"  Середня пристосованість: {np.mean(classic_fitness):.2e} ± {np.std(classic_fitness):.2e}")
    print(f"  Кращий результат: {np.min(classic_fitness):.2e}")
    
    print(f"\nПокращений ABC:")
    print(f"  Середня пристосованість: {np.mean(enhanced_fitness):.2e} ± {np.std(enhanced_fitness):.2e}")
    print(f"  Кращий результат: {np.min(enhanced_fitness):.2e}")
    
    # Візуалізація порівняння
    if classic_histories and enhanced_histories:
        min_len = min(
            min(len(h) for h in classic_histories),
            min(len(h) for h in enhanced_histories)
        )
        
        avg_classic = np.mean([h[:min_len] for h in classic_histories], axis=0)
        avg_enhanced = np.mean([h[:min_len] for h in enhanced_histories], axis=0)
        
        plot_convergence(
            [avg_classic, avg_enhanced],
            ['Класичний ABC', 'Покращений ABC'],
            'Порівняння класичного і покращеного алгоритму ABC'
        )
    
    # Візуалізація функції сфери
    print("\n\nВІЗУАЛІЗАЦІЯ ФУНКЦІЇ СФЕРИ")
    print("-" * 70)
    plot_function_contour()
    
    # Виведення підсумкової таблиці
    print("\n" + "=" * 70)
    print("ПІДСУМКОВІ РЕЗУЛЬТАТИ")
    print("=" * 70)
    
    print("\nВплив параметра limit:")
    print(f"{'Limit':<10} {'Краще':<15} {'Середнє ± std':<25} {'Ітерації':<15} {'Час (сек)':<15}")
    print("-" * 80)
    for limit, res in limit_results.items():
        print(f"{limit:<10} {res['best']:.2e}     {res['mean']:.2e} ± {res['std']:.2e}     "
              f"{res['mean_iterations']:<15.0f} {res['mean_time']:<15.2f}")
    
    print("\n\nВплив розміру колонії:")
    print(f"{'SN':<10} {'Краще':<15} {'Середнє ± std':<25} {'Ітерації':<15} {'Час (сек)':<15}")
    print("-" * 80)
    for sn, res in colony_results.items():
        print(f"{sn:<10} {res['best']:.2e}     {res['mean']:.2e} ± {res['std']:.2e}     "
              f"{res['mean_iterations']:<15.0f} {res['mean_time']:<15.2f}")

def analyze_enhancements():
    """Аналіз впливу кожного покращення окремо"""
    print("\n" + "=" * 70)
    print("АНАЛІЗ ВПЛИВУ КОЖНОГО ПОКРАЩЕННЯ ОКРЕМО")
    print("=" * 70)
    
    d = 30
    bounds = [(-100, 100) for _ in range(d)]
    results = []
    
    # Тестуємо різні комбінації покращень
    configurations = [
        ("Класичний ABC", False, False, False),
        ("Тільки адаптивний limit", True, False, False),
        ("Тільки динамічний φ", False, True, False),
        ("Тільки покращений вибір (softmax)", False, False, True),
        ("Усі три покращення", True, True, True)
    ]
    
    for config_name, adapt_limit, dyn_phi, imp_sel in configurations:
        fitness_vals = []
        time_vals = []
        
        for seed in range(5):  # 5 прогонів
            abc = EnhancedABC(
                objective_func=sphere_function,
                bounds=bounds,
                colony_size=20,
                limit=10*d,
                max_iter=300,
                seed=seed,
                adaptive_limit=adapt_limit,
                dynamic_phi=dyn_phi,
                improved_selection=imp_sel
            )
            result = abc.run(convergence_threshold=1e-6)
            fitness_vals.append(result['best_fitness'])
            time_vals.append(result['time'])
        
        mean_fitness = np.mean(fitness_vals)
        std_fitness = np.std(fitness_vals)
        mean_time = np.mean(time_vals)
        
        print(f"{config_name:<35}: {mean_fitness:.2e} ± {std_fitness:.2e} | Час: {mean_time:.2f}с")
        results.append((config_name, mean_fitness, std_fitness, mean_time))
    
    # Аналіз впливу
    print("\n" + "=" * 70)

def main():
    """Головна функція з меню"""
    print("=" * 70)
    print("ЛАБОРАТОРНА РОБОТА №3: АЛГОРИТМ ШТУЧНОЇ БДЖОЛИНОЇ КОЛОНІЇ (ABC)")
    print("=" * 70)
    
    while True:
        print("\n" + "=" * 60)
        print("ГОЛОВНЕ МЕНЮ")
        print("=" * 60)
        print("1. Запустити всі експерименти (повна лабораторна робота)")
        print("2. Аналіз впливу кожного покращення окремо")
        print("3. Візуалізація траєкторій найкращих рішень")
        print("4. Візуалізація функції сфери")
        print("5. Тестування окремих параметрів алгоритму")
        print("6. Вийти")
        print("=" * 60)
        
        choice = input("Виберіть опцію (1-6): ")
        
        if choice == '1':
            run_experiments()
        elif choice == '2':
            analyze_enhancements()
        elif choice == '3':
            plot_best_trajectories()
        elif choice == '4':
            plot_function_contour()
        elif choice == '5':
            # Тестування окремих параметрів
            d = int(input("Введіть розмірність (рекомендовано 30): ") or "30")
            sn = int(input("Введіть розмір колонії (рекомендовано 20): ") or "20")
            limit = int(input(f"Введіть limit (рекомендовано {10*d}): ") or f"{10*d}")
            max_iter = int(input("Введіть кількість ітерацій (рекомендовано 500): ") or "500")
            
            bounds = [(-100, 100) for _ in range(d)]
            abc = ArtificialBeeColony(
                objective_func=sphere_function,
                bounds=bounds,
                colony_size=sn,
                limit=limit,
                max_iter=max_iter,
                seed=42
            )
            
            result = abc.run()
            print(f"\nРезультат тестування:")
            print(f"  Краще значення: {result['best_fitness']:.6e}")
            print(f"  Кількість ітерацій: {result['iterations']}")
            print(f"  Час виконання: {result['time']:.2f} сек")
            
            # Графік збіжності
            plt.figure(figsize=(10, 6))
            plt.plot(result['best_history'], label='Краще значення')
            plt.plot(result['mean_history'], label='Середнє значення')
            plt.xlabel('Ітерація')
            plt.ylabel('Значення функції')
            plt.title('Графік збіжності ABC')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.yscale('log')
            plt.tight_layout()
            plt.show()
            
        elif choice == '6':
            print("Дякую за використання програми!")
            break
        else:
            print("Невірний вибір. Спробуйте ще раз.")

if __name__ == "__main__":
    main()