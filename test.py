def change_value(a):
  a = a + 1
  
if __name__ == "__main__":
  a = 1
  change_value(a)
  print(a)  # This will still print 1, as integers are immutable in Python.
  
  # To change the value of 'a' outside the function, you would need to return it:
  def change_value_return(a):
      return a + 1
  
  a = change_value_return(a)
  print(a)  # This will now print 2.