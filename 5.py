# 1. Import Libraries
from numpy import asarray
from numpy import arange
from numpy.random import rand
from matplotlib import pyplot


# 2. Objective Function
def objective(x):
    return (x - 3.0)**2.0


# 3. Derivative of Objective Function
def derivative(x):
    return 2.0 * (x - 3.0)


# 4. Gradient Descent Algorithm
def gradient_descent(objective, derivative, bounds, n_iter, step_size):

    # Track all solutions
    solutions, scores = list(), list()

    # Generate an initial point
    solution = bounds[:, 0] + rand(len(bounds)) * (
        bounds[:, 1] - bounds[:, 0]
    )

    # Run the gradient descent
    for i in range(n_iter):

        # Calculate gradient
        gradient = derivative(solution)

        # Take a step
        solution = solution - step_size * gradient

        # Evaluate candidate point
        solution_eval = objective(solution)

        # Store solution
        solutions.append(solution)
        scores.append(solution_eval)

        # Report progress
        print('>%d f(%s) = %.5f' % (
            i, solution, solution_eval
        ))

    return [solutions, scores]


# 5. Define Range for Input
bounds = asarray([[0.0, 6.0]])


# 6. Define Total Iterations
n_iter = 30


# 7. Define Step Size
step_size = 0.1


# 8. Perform Gradient Descent Search
solutions, scores = gradient_descent(
    objective,
    derivative,
    bounds,
    n_iter,
    step_size
)


# 9. Sample Input Range
inputs = arange(
    bounds[0, 0],
    bounds[0, 1] + 0.1,
    0.1
)


# 10. Compute Targets
results = objective(inputs)


# 11. Create a Line Plot
pyplot.plot(inputs, results, label="Objective Function")


# 12. Plot the Solutions Found
pyplot.plot(
    solutions,
    scores,
    '.-',
    color='red',
    label="Gradient Descent"
)


# 13. Show the Plot
pyplot.xlabel("Input (x)")
pyplot.ylabel("Objective Function f(x)")
pyplot.title("Gradient Descent Optimization")

pyplot.legend()
pyplot.grid(True)

pyplot.show()
