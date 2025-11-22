import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Problem 1: 10x10 Associative Memory
# --------------------------

def train_hopfield(patterns):
    N = patterns.shape[1]
    W = np.zeros((N, N))
    for p in patterns:
        W += np.outer(p, p)
    np.fill_diagonal(W, 0)
    return W

def recall_hopfield(W, state, steps=10):
    for _ in range(steps):
        for i in range(len(state)):
            state[i] = 1 if np.dot(W[i], state) >= 0 else -1
    return state

# Generate 5 random 10x10 binary patterns (+1/-1)
np.random.seed(42)
patterns = np.random.choice([1, -1], size=(5, 100))
W = train_hopfield(patterns)

# Test recall with noise
noisy_pattern = patterns[0].copy()
flip_indices = np.random.choice(100, 10, replace=False)  # flip 10 bits
noisy_pattern[flip_indices] *= -1
recalled_pattern = recall_hopfield(W, noisy_pattern.copy())

# Plot original, noisy, recalled
plt.figure(figsize=(10,3))
plt.subplot(1,3,1); plt.imshow(patterns[0].reshape(10,10), cmap='gray'); plt.title("Original")
plt.subplot(1,3,2); plt.imshow(noisy_pattern.reshape(10,10), cmap='gray'); plt.title("Noisy")
plt.subplot(1,3,3); plt.imshow(recalled_pattern.reshape(10,10), cmap='gray'); plt.title("Recalled")
plt.show()
print("Original pattern (flattened):")
print(patterns[0])
print("Noisy pattern (flattened):")
print(noisy_pattern)
print("Recalled pattern (flattened):")
print(recalled_pattern)

# --------------------------
# Problem 2: Network Capacity Experiment
# --------------------------
def test_capacity(max_patterns=20):
    success_rates = []
    for p_count in range(1, max_patterns+1):
        patterns = np.random.choice([1,-1], size=(p_count, 100))
        W = train_hopfield(patterns)
        success = 0
        for pat in patterns:
            noisy = pat.copy()
            noisy[np.random.choice(100, 5, replace=False)] *= -1
            recalled = recall_hopfield(W, noisy.copy())
            if np.array_equal(recalled, pat):
                success += 1
        success_rates.append(success/p_count)
    return success_rates

capacity_results = test_capacity()
plt.plot(range(1,21), capacity_results, marker='o')
plt.xlabel("Number of Stored Patterns")
plt.ylabel("Recall Success Rate")
plt.title("Hopfield Network Capacity")
plt.grid()
plt.show()
print("Number of stored patterns vs recall success rate:")
for i, rate in enumerate(capacity_results, start=1):
    print(f"{i} patterns: {rate*100:.2f}%")

# --------------------------
# Problem 3: Error-Correcting Capability
# --------------------------
def error_correcting(pattern, W, max_flips=50):
    correct_flips = 0
    for flips in range(max_flips):
        noisy = pattern.copy()
        noisy[np.random.choice(100, flips, replace=False)] *= -1
        recalled = recall_hopfield(W, noisy.copy())
        if np.array_equal(recalled, pattern):
            correct_flips = flips
        else:
            break
    return correct_flips

ecap = error_correcting(patterns[0], W)
print("Maximum number of bit flips corrected:", ecap)

# --------------------------
# Problem 4: Eight-Rook Problem
# --------------------------
def eight_rook_hopfield():
    N = 64
    A = 500; B = 500  # row and column penalties
    state = np.random.choice([0,1], size=N)  # initial state

    # Weight matrix based on constraints
    W = np.zeros((N,N))
    # Row constraints
    for r in range(8):
        row_idx = np.arange(r*8, r*8+8)
        for i in row_idx:
            for j in row_idx:
                if i != j: W[i,j] -= A
    # Column constraints
    for c in range(8):
        col_idx = np.arange(c, 64, 8)
        for i in col_idx:
            for j in col_idx:
                if i != j: W[i,j] -= B

    # Bias term
    theta = np.zeros(N)

    # Update asynchronously
    for _ in range(1000):
        i = np.random.randint(0, N)
        net_input = np.dot(W[i], state) - theta[i]
        state[i] = 1 if net_input >= 0 else 0

    # Plot board
    plt.imshow(state.reshape(8,8), cmap='gray')
    plt.title("Eight-Rook Placement")
    plt.show()

eight_rook_hopfield()

# --------------------------
# Problem 5: TSP 10 cities
# --------------------------
import numpy as np
import matplotlib.pyplot as plt

VERBOSE = True
RNG = np.random.default_rng(42)

class HopfieldTSP:
    def __init__(self, coords, A=500.0, B=500.0, C=200.0, D=500.0, dt=0.01):
        # coords: array shape (n,2)
        self.coords = np.array(coords)
        self.n = len(coords)
        self.N = self.n * self.n
        # distance matrix
        self.d = np.sqrt(((self.coords[:,None,:] - self.coords[None,:,:])**2).sum(axis=2))
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.dt = dt
        # initialize continuous variables u and outputs x = sigmoid(u)
        self.u = RNG.normal(0,0.1,size=(self.n,self.n))
        self.x = self.sigmoid(self.u)

    def sigmoid(self, u, beta=5.0):
        return 1.0 / (1.0 + np.exp(-beta * u))

    def energy(self, x):
        # x is (n,n) continuous in [0,1]
        term1 = self.A * np.sum((np.sum(x, axis=1) - 1.0)**2)
        term2 = self.B * np.sum((np.sum(x, axis=0) - 1.0)**2)
        # distance term: sum_{i,j,t} d_{i,j} x_{i,t} x_{j,t+1}
        term3 = 0.0
        for t in range(self.n):
            t1 = (t+1) % self.n
            term3 += np.sum(self.d * (x[:,t][:,None] * x[:,t1][None,:]))
        term3 = self.C * term3
        # optional small negative bias to push to binary
        term4 = self.D * np.sum(x*(1.0-x))
        return term1 + term2 + term3 + term4

    def step(self):
        # compute net input according to derivatives from energy
        x = self.x
        # row and column constraints
        row_term = -2.0 * self.A * (np.sum(x, axis=1) - 1.0)[:,None]
        col_term = -2.0 * self.B * (np.sum(x, axis=0) - 1.0)[None,:]
        # distance coupling
        dist_term = np.zeros_like(x)
        for t in range(self.n):
            t1 = (t+1) % self.n
            # contribution from x_{:,t1}
            dist_term[:,t] += -self.C * np.sum(self.d * x[:,t1][None,:], axis=1)
            # contribution from previous time slot
            tprev = (t-1) % self.n
            dist_term[:,t] += -self.C * np.sum(self.d * x[:,tprev][None,:], axis=1)
        # damping term encourages binary values
        bias_term = -self.D * (1.0 - 2.0*x)
        net = row_term + col_term + dist_term + bias_term
        # update u and x
        self.u = self.u + self.dt * (-self.u + net)
        self.x = self.sigmoid(self.u)
        return self.x

    def run(self, max_iters=10000, tol=1e-5, report_every=500):
        prev_energy = self.energy(self.x)
        if VERBOSE:
            print(f"Initial energy: {prev_energy:.3f}")
        for it in range(max_iters):
            self.step()
            if it % report_every == 0:
                E = self.energy(self.x)
                if VERBOSE:
                    print(f"Iter {it}: E={E:.3f}")
                if abs(E - prev_energy) < tol:
                    if VERBOSE:
                        print(f"Energy change below tol at iter {it}")
                    break
                prev_energy = E
        if VERBOSE:
            print(f"Finished at iter {it}, energy {prev_energy:.3f}")
        return self.x

    def extract_tour(self):
        # Discretize: for each time slot t, choose city with max x[:,t]
        xbin = np.zeros_like(self.x, dtype=int)
        for t in range(self.n):
            idx = int(np.argmax(self.x[:,t]))
            xbin[idx,t] = 1
        # Now build tour sequence by reading time slots
        tour = [int(np.argmax(xbin[:,t])) for t in range(self.n)]
        return tour, xbin

# prepare random city coordinates
n_cities = 10
coords = RNG.random((n_cities,2)) * 100.0

# run Hopfield-TSP
tsp = HopfieldTSP(coords, A=500.0, B=500.0, C=2.0, D=500.0, dt=0.01)
_x = tsp.run(max_iters=5000, report_every=500)

tour, xbin = tsp.extract_tour()

# compute total tour length
def tour_length(tour, coords):
    L = 0.0
    for i in range(len(tour)):
        a = tour[i]
        b = tour[(i+1)%len(tour)]
        L += np.linalg.norm(coords[a]-coords[b])
    return L

L = tour_length(tour, coords)
print('Extracted tour (city indices):', tour)
print('Tour length:', L)
print('Number of weights needed (100 neurons => full W matrix entries):', (n_cities*n_cities)**2)

# visualize tour
plt.figure(figsize=(5,5))
coords_cycle = coords[np.array(tour + [tour[0]])]
plt.plot(coords_cycle[:,0], coords_cycle[:,1], '-o')
for i,(x,y) in enumerate(coords):
    plt.text(x+0.5,y+0.5,str(i))
plt.title(f'Extracted tour length {L:.2f}')
plt.show()