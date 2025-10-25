import csv
import matplotlib.pyplot as plt

LEARNING_RATE = 0.1
ITERATIONS = 10000

def normalize(data):
    min_val = min(data)
    max_val = max(data)
    if max_val == min_val:
        return [0.0] * len(data), min_val, max_val
    return [(x - min_val) / (max_val - min_val) for x in data], min_val, max_val

def predicted_price_func(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)

def main():
    try:
        with open('data.csv', 'r') as f:
            reader = csv.reader(f)
            next(reader)
            data = [(int(row[0]), int(row[1])) for row in reader]
    except FileNotFoundError:
        print("Файл 'data.csv' не найден.")
        return
    except (ValueError, IndexError):
        print("Неверный формат данных в 'data.csv'.")
        return

    mileages = [row[0] for row in data]
    prices = [row[1] for row in data]

    norm_mileages, min_mileage, max_mileage = normalize(mileages)
    norm_prices, min_price, max_price = normalize(prices)
    
    m = len(norm_mileages)

    theta0 = 0.0
    theta1 = 0.0
    mse_history = []

    for i in range(ITERATIONS):
        sum_error0 = 0
        sum_error1 = 0
        
        for j in range(m):
            error = predicted_price_func(norm_mileages[j], theta0, theta1) - norm_prices[j]
            sum_error0 += error
            sum_error1 += error * norm_mileages[j]
        
        tmp0 = LEARNING_RATE * (1/m) * sum_error0
        tmp1 = LEARNING_RATE * (1/m) * sum_error1
        
        theta0 -= tmp0
        theta1 -= tmp1

        total_squared_error = 0
        for j in range(m):
            prediction = predicted_price_func(norm_mileages[j], theta0, theta1)
            total_squared_error += (prediction - norm_prices[j]) ** 2
        
        mse = total_squared_error / m
        mse_history.append(mse)
    
    print("Обучение завершено.")
    print(f"Найденные коэффициенты: theta0 = {theta0}, theta1 = {theta1}")

    norm_params = (min_mileage, max_mileage, min_price, max_price)
    calculate_metrics(mileages, prices, theta0, theta1, norm_params)
    visualize(mileages, prices, theta0, theta1, norm_params)
    plot_mse_history(mse_history)

    try:
        with open('weights.txt', 'w') as f:
            f.write(f"{theta0}\n")
            f.write(f"{theta1}\n")
            f.write(f"{min_mileage}\n")
            f.write(f"{max_mileage}\n")
            f.write(f"{min_price}\n")
            f.write(f"{max_price}\n")
        print("Коэффициенты сохранены в 'weights.txt'.")
    except IOError:
        print("Не удалось сохранить файл 'weights.txt'.")

def visualize(mileages, prices, theta0_norm, theta1_norm, norm_params):

    min_mileage, max_mileage, min_price, max_price = norm_params
    
    real_theta1 = theta1_norm * (max_price - min_price) / (max_mileage - min_mileage)
    real_theta0 = (theta0_norm * (max_price - min_price) + min_price) - real_theta1 * min_mileage

    print(f"\nРеальные коэффициенты для предсказания:")
    print(f"y = {real_theta0:.2f} + ({real_theta1:.4f}) * x")

    plt.figure(figsize=(10, 6))
    plt.scatter(mileages, prices, alpha=0.7, label='Реальные данные')
    
    line_x = [min(mileages), max(mileages)]
    line_y = [real_theta0 + real_theta1 * x for x in line_x]
    
    plt.plot(line_x, line_y, color='red', linewidth=2, label='Линия регрессии')
    
    plt.title('Линейная регрессия: Цена vs Пробег')
    plt.xlabel('Пробег (км)')
    plt.ylabel('Цена')
    plt.legend()
    plt.grid(True)
    plt.show()

def calculate_metrics(mileages, prices, theta0_norm, theta1_norm, norm_params):
    min_mileage, max_mileage, min_price, max_price = norm_params
    
    real_theta1 = theta1_norm * (max_price - min_price) / (max_mileage - min_mileage)
    real_theta0 = (theta0_norm * (max_price - min_price) + min_price) - real_theta1 * min_mileage

    predictions = [real_theta0 + real_theta1 * m for m in mileages]
    
    mean_price = sum(prices) / len(prices)
    rss = sum([(p_real - p_pred)**2 for p_real, p_pred in zip(prices, predictions)])
    tss = sum([(p_real - mean_price)**2 for p_real in prices])
    
    if tss == 0:
        return 1.0 
        
    r2 = 1 - (rss / tss)
    print(f"\nКачество модели (R-квадрат): {r2:.4f}")
    if r2 > 0.8:
        print("Отличный показатель")
    elif r2 > 0.6:
        print("Хороший показатель")
    elif r2 > 0.4:
        print("Удовлетворительный показатель")
    else:
        print("Модель объясняет лишь малую часть данных")

def plot_mse_history(history):
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(history)), history)
    plt.title('Изменение MSE в процессе обучения')
    plt.xlabel('Итерация')
    plt.ylabel('Среднеквадратичная ошибка (MSE)')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()