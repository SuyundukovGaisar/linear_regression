def load_weights():
    try:
        with open('weights.txt', 'r') as f:
            lines = f.readlines()
            theta0 = float(lines[0])
            theta1 = float(lines[1])
            min_mileage = float(lines[2])
            max_mileage = float(lines[3])
            min_price = float(lines[4])
            max_price = float(lines[5])
            return theta0, theta1, min_mileage, max_mileage, min_price, max_price
    except (FileNotFoundError, IndexError, ValueError):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

def predicted_price_func(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)

def main():
    theta0, theta1, min_mileage, max_mileage, min_price, max_price = load_weights()
    
    while True:
        try:
            mileage_input = input("Введите пробег автомобиля: ")
            mileage = float(mileage_input)
            if mileage < 0:
                print("Пробег не может быть отрицательным.")
                continue
            break
        except ValueError:
            print("Введено не число.")

    if max_mileage == min_mileage:
        predicted_price = 0.0
    else:
        if not (min_mileage <= mileage <= max_mileage):
            print("\nВведенный пробег находится вне диапазона данных, на которых обучалась модель.")

        norm_mileage = (mileage - min_mileage) / (max_mileage - min_mileage)
        
        norm_price = predicted_price_func(norm_mileage, theta0, theta1)
        
        predicted_price = norm_price * (max_price - min_price) + min_price
    if(predicted_price < 0):
        print("Бесплатно")
    
    print(f"Предполагаемая стоимость автомобиля с пробегом {int(mileage)} км: {predicted_price:.2f}")

if __name__ == "__main__":
    main()