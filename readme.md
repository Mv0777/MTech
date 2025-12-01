"""
TSP solver using a Genetic Algorithm (GA)

Save as `tsp_ga.py` and run with: python tsp_ga.py

Dependencies: numpy, matplotlib

This script implements:
 - random city generation or load your own city list
 - distance matrix
 - population initialization
 - fitness evaluation (route distance)
 - selection (tournament)
 - ordered crossover (OX)
 - swap mutation
 - elitism
 - plotting of best route and convergence

Functions are commented and parameters are exposed in `if __name__ == '__main__'`.
"""

import random
import math
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

City = Tuple[float, float]
Route = List[int]

# -------------------------- Utility functions --------------------------

def euclidean(a: City, b: City) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])


def compute_distance_matrix(cities: List[City]) -> np.ndarray:
    n = len(cities)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i+1, n):
            d = euclidean(cities[i], cities[j])
            mat[i, j] = mat[j, i] = d
    return mat


# -------------------------- GA components --------------------------

def create_route(n_cities: int) -> Route:
    route = list(range(n_cities))
    random.shuffle(route)
    return route


def initial_population(pop_size: int, n_cities: int) -> List[Route]:
    return [create_route(n_cities) for _ in range(pop_size)]


def route_distance(route: Route, dist_mat: np.ndarray) -> float:
    d = 0.0
    for i in range(len(route)):
        a = route[i]
        b = route[(i+1) % len(route)]
        d += dist_mat[a, b]
    return d


def rank_population(population: List[Route], dist_mat: np.ndarray) -> List[Tuple[int, float]]:
    # Returns list of (index, distance) sorted by distance (ascending)
    fitness_results = [(i, route_distance(route, dist_mat)) for i, route in enumerate(population)]
    return sorted(fitness_results, key=lambda x: x[1])


def tournament_selection(population: List[Route], dist_mat: np.ndarray, k: int = 3) -> Route:
    # Pick k individuals at random and return the best
    selected = random.sample(population, k)
    ranked = sorted(selected, key=lambda r: route_distance(r, dist_mat))
    return ranked[0]


def ordered_crossover(parent1: Route, parent2: Route) -> Route:
    # OX (Ordered Crossover)
    size = len(parent1)
    child = [-1] * size

    a, b = sorted(random.sample(range(size), 2))
    # copy slice from parent1
    child[a:b+1] = parent1[a:b+1]

    # fill remaining positions from parent2 in order
    p2_idx = 0
    for i in range(size):
        if child[i] == -1:
            while parent2[p2_idx] in child:
                p2_idx += 1
            child[i] = parent2[p2_idx]
            p2_idx += 1
    return child


def swap_mutation(route: Route, mutation_rate: float) -> Route:
    r = route[:]
    for i in range(len(r)):
        if random.random() < mutation_rate:
            j = random.randrange(len(r))
            r[i], r[j] = r[j], r[i]
    return r


def next_generation(current_pop: List[Route], dist_mat: np.ndarray, elite_size: int,
                    mutation_rate: float, tournament_k: int) -> List[Route]:
    pop_size = len(current_pop)
    ranked = rank_population(current_pop, dist_mat)

    # Elitism: carry over the best elite_size individuals
    new_pop = [current_pop[idx] for idx, _ in ranked[:elite_size]]

    # Create rest of new population
    while len(new_pop) < pop_size:
        # selection
        parent1 = tournament_selection(current_pop, dist_mat, k=tournament_k)
        parent2 = tournament_selection(current_pop, dist_mat, k=tournament_k)
        # crossover
        child = ordered_crossover(parent1, parent2)
        # mutation
        child = swap_mutation(child, mutation_rate)
        new_pop.append(child)

    return new_pop


# -------------------------- Helpers for plotting & I/O --------------------------

def plot_route(cities: List[City], best_route: Route, title: str = 'Best route') -> None:
    xs = [cities[i][0] for i in best_route] + [cities[best_route[0]][0]]
    ys = [cities[i][1] for i in best_route] + [cities[best_route[0]][1]]
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, marker='o')
    for i, idx in enumerate(best_route):
        plt.text(cities[idx][0], cities[idx][1], str(idx))
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.show()


def plot_convergence(history: List[float]) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.title('Convergence (best route distance per generation)')
    plt.xlabel('Generation')
    plt.ylabel('Distance')
    plt.tight_layout()
    plt.show()


# -------------------------- Main GA Runner --------------------------

def run_ga(cities: List[City], pop_size: int = 100, generations: int = 500,
           elite_size: int = 5, mutation_rate: float = 0.01, tournament_k: int = 5,
           verbose: bool = True) -> Tuple[Route, float, List[float]]:
    n_cities = len(cities)
    dist_mat = compute_distance_matrix(cities)
    population = initial_population(pop_size, n_cities)

    best_distance_history = []

    for gen in range(generations):
        ranked = rank_population(population, dist_mat)
        best_idx, best_dist = ranked[0]
        best_distance_history.append(best_dist)

        if verbose and (gen % max(1, generations // 10) == 0 or gen == generations-1):
            print(f'Generation {gen:4d} | Best distance: {best_dist:.4f}')

        population = next_generation(population, dist_mat, elite_size, mutation_rate, tournament_k)

    # final best
    ranked = rank_population(population, dist_mat)
    best_idx, best_dist = ranked[0]
    best_route = population[best_idx]

    if verbose:
        print(f'Finished. Best distance: {best_dist:.4f}')

    return best_route, best_dist, best_distance_history


# -------------------------- Example usage --------------------------

if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)

    # Example: generate random cities inside a 100x100 square
    N_CITIES = 30
    cities = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(N_CITIES)]

    # GA parameters
    POP_SIZE = 200
    GENERATIONS = 500
    ELITE_SIZE = 10
    MUTATION_RATE = 0.02
    TOURNAMENT_K = 5

    best_route, best_dist, history = run_ga(cities, pop_size=POP_SIZE, generations=GENERATIONS,
                                           elite_size=ELITE_SIZE, mutation_rate=MUTATION_RATE,
                                           tournament_k=TOURNAMENT_K, verbose=True)

    print('\nBest route (indices):', best_route)
    print('Best distance:', best_dist)

    # Plots
    plot_route(cities, best_route, title=f'Best route (distance={best_dist:.2f})')
    plot_convergence(history)
