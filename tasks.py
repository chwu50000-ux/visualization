import numpy as np
import matplotlib.pyplot as plt
"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], alpha=0.4, cmap='Set2')
    ax.scatter(X[:,0], X[:,1], c=y, cmap='Set2', edgecolors='k', linewidth=0.5)
    ax.set_xlabel('Petal length (cm)')
    ax.set_ylabel('Petal width (cm)')

def plot_probabilities(axes, xx, yy, probabilities, class_names):
    levels = np.linspace(0, 1, 21)
    for i, ax in enumerate(axes):
        prob = probabilities[:, :, i]
        im = ax.contourf(xx, yy, prob, levels=levels, cmap='viridis', alpha=0.9)
        ax.set_title(f'{class_names[i]} probability')
        ax.set_xlabel('Petal length (cm)')
        ax.set_ylabel('Petal width (cm)')
        plt.colorbar(im, ax=ax, label='Probability')


def plot_boundary_3d(ax, model, X, y):
    w = model.coef_[0]
    b = model.intercept_[0]
    
    x2_min, x2_max = X[:,0].min()-0.3, X[:,0].max()+0.3
    x3_min, x3_max = X[:,1].min()-0.3, X[:,1].max()+0.3
    x2_grid, x3_grid = np.meshgrid(
        np.linspace(x2_min, x2_max, 30),
        np.linspace(x3_min, x3_max, 30)
    )
    x4_boundary = -(w[0]*x2_grid + w[1]*x3_grid + b) / w[2]
    
    ax.plot_surface(x2_grid, x3_grid, x4_boundary, alpha=0.5, color='gray', edgecolor='none')
    
    colors = ['blue', 'red']
    labels = ['versicolor', 'virginica']
    for cls in [1, 2]:
        mask = (y == cls)
        ax.scatter(X[mask,0], X[mask,1], X[mask,2],
                   c=colors[cls-1], label=labels[cls-1], s=30, edgecolors='k')
    
    ax.set_xlabel('Sepal width (cm)')
    ax.set_ylabel('Petal length (cm)')
    ax.set_zlabel('Petal width (cm)')
    ax.legend()


def plot_probability_3d(ax, model, X, y):
    x2_range = np.linspace(X[:,0].min()-0.3, X[:,0].max()+0.3, 14)
    x3_range = np.linspace(X[:,1].min()-0.3, X[:,1].max()+0.3, 14)
    x4_range = np.linspace(X[:,2].min()-0.3, X[:,2].max()+0.3, 14)
    x2g, x3g, x4g = np.meshgrid(x2_range, x3_range, x4_range, indexing='ij')
    probes = np.c_[x2g.ravel(), x3g.ravel(), x4g.ravel()]

    proba = model.predict_proba(probes)[:, 1].reshape(x2g.shape)

    sc = ax.scatter(x2g, x3g, x4g, c=proba, cmap='coolwarm',
                    vmin=0, vmax=1, s=10, alpha=0.35)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('P(virginica)')

    for cls, col, lab in [(1, 'blue', 'versicolor'), (2, 'red', 'virginica')]:
        m = (y == cls)
        ax.scatter(X[m,0], X[m,1], X[m,2], c=col, s=45,
                   edgecolors='k', linewidths=1.0, label=lab)

    ax.set_xlabel('Sepal width (cm)')
    ax.set_ylabel('Petal length (cm)')
    ax.set_zlabel('Petal width (cm)')
    ax.legend(loc='upper left')


def plot_combined_3d(ax, model, X, y):
    """Task4 extension: combine 3D boundary plane and probability cloud."""
    w = model.coef_[0]
    b = model.intercept_[0]
    
    x2_min, x2_max = X[:,0].min()-0.3, X[:,0].max()+0.3
    x3_min, x3_max = X[:,1].min()-0.3, X[:,1].max()+0.3
    x2_grid, x3_grid = np.meshgrid(
        np.linspace(x2_min, x2_max, 28),
        np.linspace(x3_min, x3_max, 20)
    )
    x4_boundary = -(w[0]*x2_grid + w[1]*x3_grid + b) / w[2]
    
    ax.plot_surface(x2_grid, x3_grid, x4_boundary,
                    alpha=0.22, color='gray', edgecolor='none')
    
    n = 11
    x2v = np.linspace(x2_min, x2_max, n)
    x3v = np.linspace(x3_min, x3_max, n)
    x4v = np.linspace(X[:,2].min()-0.3, X[:,2].max()+0.3, n)
    x2g, x3g, x4g = np.meshgrid(x2v, x3v, x4v, indexing='ij')
    probes = np.c_[x2g.ravel(), x3g.ravel(), x4g.ravel()]
    proba = model.predict_proba(probes)[:, 1].reshape(x2g.shape)
    
    sc = ax.scatter(x2g, x3g, x4g, c=proba, cmap='coolwarm',
                    vmin=0, vmax=1, s=8, alpha=0.55, marker='o')
    cbar = plt.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
    cbar.set_label('P(virginica)')
    
    for cls, col, lab in [(1, '#3366FF', 'versicolor'), (2, '#FF3333', 'virginica')]:
        m = (y == cls)
        ax.scatter(X[m,0], X[m,1], X[m,2], c=col, s=60,
                   edgecolors='k', linewidths=1.2, label=lab)
    
    ax.set_xlabel('Sepal width (cm)')
    ax.set_ylabel('Petal length (cm)')
    ax.set_zlabel('Petal width (cm)')
    ax.legend(loc='upper left')
